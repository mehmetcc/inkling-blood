"""Regression tests for the overnight runner. Run with python3 tests/test_overnight_queue.py."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / ".agents/skills/inkling-worker/scripts/run_queue.py"
spec = importlib.util.spec_from_file_location("run_queue", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

UNLOADED = {"loaded": False, "metal_live_bufs": 0, "metal_arena_chunks": 0}


class WatchdogTests(unittest.TestCase):
    def test_swapout_limit_even_when_net_swap_is_flat(self):
        state = {"peak_pressure": 1, "swap_start_mb": None}
        def sample(pages):
            return f"Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapouts: {pages}.\n"
        with patch.object(runner, "get_swap_used_mb", return_value=4.0), patch.object(
            runner.subprocess, "check_output", side_effect=["1", sample(12345), "1", sample(12346)]
        ):
            runner.sample_host(state, 0)
            with self.assertRaises(runner.HealthStop):
                runner.sample_host(state, 0)
        self.assertEqual(state["swap_delta_mb"], 0)
        self.assertEqual(state["swapout_mb"], 1 / 64)

    def test_shrink_requires_confirmation(self):
        with patch.object(runner, "http_json", return_value={"loaded": True, "cache_max_mb": 256}):
            with self.assertRaises(runner.HealthStop):
                runner.apply_memory_policy("http://localhost", "shrink", 256)

    def test_shrink_uses_exact_model_floor(self):
        floor = 5 * 1024**2 + 321
        for target in (0, 4, 5, 6):
            budget = max(floor, target * 1024**2)
            h = dict(loaded=True, cache_min_slab_bytes=floor, cache_max_bytes=budget,
                     cache_resident_bytes=floor)
            with self.subTest(target=target), patch.object(runner, "http_json", return_value=h):
                runner.apply_memory_policy("local", "shrink", target)
                h["cache_max_bytes"] += 1
                with self.assertRaises(runner.HealthStop):
                    runner.apply_memory_policy("local", "shrink", target)

    def test_health_checkpoint_precedes_chat_completion_and_unload(self):
        started, release, finished = Event(), Event(), Event()
        def chat(**kwargs):
            started.set()
            try:
                release.wait(2)
                return "late result", {}
            finally:
                finished.set()
        def sample(state, limit):
            if started.is_set():
                raise runner.HealthStop("in-flight pressure")
        with tempfile.TemporaryDirectory() as cwd:
            d = Path(cwd)
            queue = d / "tasks.json"
            queue.write_text(json.dumps({"tasks": [{"id": "one", "out": "result"}]}))
            def http(url, **kwargs):
                if url.endswith("/admin/unload"):
                    self.assertFalse(finished.is_set())
                    self.assertIn("in-flight pressure", (d / "tasks.json.report.md").read_text())
                    self.assertEqual(json.loads((d / "tasks.json.state.json").read_text())["run_status"],
                                     "halted_health")
                return UNLOADED
            try:
                with patch.object(sys, "argv", ["run_queue", str(queue)]), patch.object(
                    runner, "sample_host", side_effect=sample
                ), patch.object(runner, "http_json", side_effect=http), patch.object(
                    runner, "call_inkling_chat", side_effect=chat
                ), patch.object(runner, "POLL_SECONDS", .01):
                    self.assertEqual(runner.main(), 3)
                    self.assertFalse(finished.is_set())
                    self.assertNotIn("cleanup:", (d / "tasks.json.report.md").read_text())
            finally:
                release.set()
                finished.wait(2)
            self.assertFalse((d / "result").exists())

    def test_post_gate_halt_preserves_failure_and_unloads_once(self):
        with tempfile.TemporaryDirectory() as cwd:
            d = Path(cwd)
            queue = d / "tasks.json"
            queue.write_text(json.dumps({"tasks": [{"id": "one"}], "final_verify_memory": "keep",
                                         "final_verify_cmd": "exit 7"}))
            unloads = []
            def http(url, **kwargs):
                if url.endswith("/admin/unload"):
                    unloads.append(url)
                return {**UNLOADED, "phys_mb": 1}
            def sample(state, limit):
                state.update(last_pressure=1, swapout_mb=1/64)
                if unloads:
                    raise runner.HealthStop("post-gate swap")
            with patch.object(sys, "argv", ["run_queue", str(queue)]), patch.object(
                runner, "sample_host", side_effect=sample
            ), patch.object(runner, "http_json", side_effect=http), patch.object(
                runner, "call_inkling_chat", return_value=("ok", {})
            ):
                self.assertEqual(runner.main(), 3)
            state = json.loads((d / "tasks.json.state.json").read_text())
            self.assertEqual(state["run_status"], "failed_final_verify")
            self.assertFalse(state["final_verify"]["passed"])
            self.assertEqual(state["halt_reason"], "post-gate swap")
            self.assertEqual(len(unloads), 1)
            self.assertIn("0.02 MiB", (d / "tasks.json.report.md").read_text())

    def test_startup_red_pressure(self):
        state = {"peak_pressure": 1, "swap_start_mb": None}
        with patch.object(runner, "get_swap_used_mb", return_value=0), patch.object(
            runner.subprocess, "check_output", side_effect=["4", "page size of 4096 bytes\nSwapouts: 0."]
        ), self.assertRaises(runner.HealthStop):
            runner.sample_host(state, 512)

    def test_unconfirmed_unload_blocks_compiler_and_restores_candidate(self):
        for response in ({"loaded": True}, OSError("unavailable")):
            with self.subTest(response=response), tempfile.TemporaryDirectory() as cwd:
                d = Path(cwd)
                (d / "work").write_text("original")
                queue = d / "tasks.json"
                queue.write_text(json.dumps({"tasks": [{"id": "one", "out": "work",
                    "pre_verify_memory": "unload", "verify_cmd": "touch launched"}]}))
                with patch.object(sys, "argv", ["run_queue", str(queue)]), patch.object(
                    runner, "sample_host"
                ), patch.object(runner, "call_inkling_chat", return_value=("new", {})), patch.object(
                    runner, "http_json", side_effect=[{"phys_mb": 1}, response, UNLOADED]
                ):
                    self.assertEqual(runner.main(), 3)
                self.assertEqual((d / "work").read_text(), "original")
                self.assertFalse((d / "launched").exists())
                state = json.loads((d / "tasks.json.state.json").read_text())
                self.assertEqual(state["tasks"]["one"]["status"], "pending")
                self.assertIn("unload failed", state["halt_reason"])

    def test_active_final_build_is_stopped_with_its_children(self):
        with tempfile.TemporaryDirectory() as cwd:
            d = Path(cwd)
            queue = d / "tasks.json"
            queue.write_text(json.dumps({"tasks": [{"id": "one"}], "final_verify_memory": "unload",
                "final_verify_cmd": "touch started; (sleep .5; touch leaked) & wait"}))
            def sample(state, limit):
                state["last_pressure"] = 1
                if (d / "started").exists():
                    raise runner.HealthStop("pressure=4 during final gate")
            with patch.object(sys, "argv", ["run_queue", str(queue)]), patch.object(
                runner, "sample_host", side_effect=sample
            ), patch.object(runner, "call_inkling_chat", return_value=("ok", {})), patch.object(
                runner, "http_json", return_value={**UNLOADED, "phys_mb": 42}
            ), patch.object(runner, "POLL_SECONDS", .025):
                self.assertEqual(runner.main(), 3)
            self.assertTrue((d / "started").exists())
            time.sleep(.55)
            self.assertFalse((d / "leaked").exists())
            self.assertIn("pressure=4 during final gate", (d / "tasks.json.report.md").read_text())

    def test_auto_profile_selects_memory_policy_and_env_by_command(self):
        mem, env, prof = runner.resolve_verify_policy("cargo test --quiet", "auto", None, None)
        self.assertEqual((mem, prof), ("unload", "heavy"))
        self.assertEqual(env["CARGO_BUILD_JOBS"], "2")

        mem, env, prof = runner.resolve_verify_policy("blood build inkling.main -o ./inkling", "auto", None, None)
        self.assertEqual((mem, prof), ("unload", "heavy"))

        mem, env, prof = runner.resolve_verify_policy("npm run build", "auto", None, None)
        self.assertEqual((mem, prof), ("shrink", "medium"))
        self.assertEqual(env["NODE_OPTIONS"], "--max-old-space-size=1024")

        mem, env, prof = runner.resolve_verify_policy("npm run build", "auto", None, None, is_final=True)
        self.assertEqual((mem, prof), ("unload", "medium"))

        mem, env, prof = runner.resolve_verify_policy("pytest -q && npx tsc --noEmit", "auto", None, None)
        self.assertEqual((mem, prof, env), ("keep", "light", {}))

        # Explicit overrides always win over auto/profile
        mem, env, prof = runner.resolve_verify_policy(
            "cargo test", "auto", "shrink", {"CARGO_BUILD_JOBS": "1"}
        )
        self.assertEqual((mem, prof), ("shrink", "heavy"))
        self.assertEqual(env["CARGO_BUILD_JOBS"], "1")


if __name__ == "__main__":
    unittest.main()
