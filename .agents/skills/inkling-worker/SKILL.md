---
name: inkling-worker
description: >-
  Delegate bite-sized, well-specified coding, test-writing, transformation, and
  summarization subtasks to the local Inkling 2 Mini daemon (`inkling serve` at
  http://127.0.0.1:8080/v1/chat/completions) on Apple Silicon, and review/verify
  its output. Use whenever the user asks to offload work to the local Inkling
  model, run a planner-worker coding flow, or start/check the local Inkling
  daemon.
---

# Inkling 2 Mini Local Worker (`inkling serve`)

You are the **Planner & Reviewer**. **Inkling 2 Mini** (26.4B sparse looped MoE running locally via `/Users/newton/Desktop/Projects/inkling-blood/inkling`) is your zero-cost **Junior Worker** running over an OpenAI-compatible HTTP API at `http://127.0.0.1:8080`.

On a 16 GB Apple M3, a warmed-up daemon runs at **~3.5–6.5 tok/s** with **0 swap thrashing**, **multi-slot LCP KV+conv prefix caching**, and **zero-RAM speculative decoding**. Treat it as a patient, free specialist for tight, self-contained tasks—never as an autonomous architect.

---

## 0. Mandatory Anti-Slacking & Patience Rules (READ FIRST)

When the user asks you to delegate coding work to Inkling, **wall-clock time is FREE and cloud output tokens are precious** (especially on long or overnight `/goal` runs):

1. **NEVER abandon Inkling just because it feels slow.** A 200–400 token Inkling call naturally takes **30–120 seconds** on an M3 Air. Do NOT get impatient, kill it early, or silently write remaining delegatable files yourself to "go faster."
2. **Wait properly for live-streaming calls:** [ask_inkling.py](./scripts/ask_inkling.py) streams tokens live over SSE as they generate. Invoke it with a generous command timeout (`>= 300s`), let background notifications wake you, and never assume a silent 10–25s prefill window means it is stuck.
3. **Chunk large files instead of taking them over:** If a delegatable file needs 300–600 lines (e.g. a data table, CSS sheet, test suite, or multi-function utility module), **do NOT write it yourself**—split it into **2–4 sequential Inkling calls** (~100–150 lines / `--max-tokens 384–512` each) and assemble/verify them.
4. **Write straight to files to save planner context tokens:** Use `--out path/to/file --strip-fences` (or `--append` for chunked files) so Inkling writes directly to disk instead of dumping 200+ lines into chat stdout. Then compile/test immediately and only read the file if a check fails or needs review—this keeps cloud input tokens and 5h quota burn minimal.
5. **Only write a delegatable subtask yourself if:**
   - It genuinely belongs in the "Bad fit" column below (architecture, complex cross-file invariants, security/crypto, ambiguous debugging), **OR**
   - You actually delegated it to Inkling AND it failed verification **twice** (initial attempt + 1 targeted error-feedback repair call).
6. **Account for delegation at the end:** In your final summary to the user, report a brief tally: how many modules/subtasks Inkling generated vs. how many you wrote directly (and the concrete reason for any direct takeover).

---

## 1. Decide What to Delegate (vs. Keep Yourself)

| Good fit for Inkling (MUST delegate) | Bad fit (do yourself) |
|---|---|
| Pure helper functions, parsers, formatters, validators | Multi-file architecture, design, or API boundaries |
| UI components, CSS/SVG styling blocks, animations, WebAudio/canvas helpers | Cross-file refactors with subtle shared invariants |
| Static data tables, mock fixtures, schemas, config boilerplate | Security-critical, crypto, or concurrency-subtle code |
| Unit tests & edge-case test suites for existing code | Debugging ambiguous runtime failures without a minimal repro |
| Mechanical transforms (JSON/CSV/YAML/SQL/regex) & docstrings/READMEs | Unchunked single calls needing >600 output tokens (split into 2–4 sequential calls instead!) |
| Summarizing long logs, diffs, or command outputs | Anything requiring web search or live tool exploration |

**Rule of thumb:** If you can specify the exact inputs, outputs, constraints, and acceptance criteria in <25 lines and the chunk is <150 lines, **delegate it to Inkling—do not slack and write it yourself.**

---

## 2. Check or Start the Daemon

Always check `/health` first:

```bash
curl -fsS http://127.0.0.1:8080/health
```

If it is not running, start it in the background (auto-unloads Metal buffers after 10 min idle so RAM stays healthy):

```bash
cd /Users/newton/Desktop/Projects/inkling-blood && \
  ./inkling serve models/Inkling-2-Mini-UD-IQ4_XS.gguf \
    --no-download --port 8080 --kv q4 --ctx 8192 --effort none --idle-timeout 600 \
    > /tmp/inkling-serve.log 2>&1 &
```

Wait until `curl -fsS http://127.0.0.1:8080/health` returns `"status":"ok"`.
- **Keep requests sequential:** `inkling serve` serves one completion at a time on the Metal GPU; do not fan out parallel HTTP requests to it.
- **Health signals in `/health`:** check `loaded`, `phys_mb`, `avail_mb`, `vm_pressure` (`1`=green, `2`=yellow, `4`=red), `metal_arena_chunks`, `cache_hit_pct`, `prefix_hits`, `prefix_tokens_saved`, and `spec_accepted`/`spec_drafted`. Leaving `--expert-cache-mb 0` uses the **elastic live-RAM guardian** (1.25 GB OS breathing margin, draining 32 MB arena chunks immediately on yellow/red pressure).
- **On-demand memory control endpoints** (use whenever a build/test step needs extra RAM):
  - `POST http://127.0.0.1:8080/admin/shrink` with `{"target_mb": 1024}` (or `?target_mb=1024`): immediately drains upper 32 MB Metal arena chunks back to macOS in `<5 ms` without unloading the model; the elastic guardian expands back automatically on the next inference call.
  - `POST http://127.0.0.1:8080/admin/unload`: immediately unloads the model and frees all Metal memory (`metal_live_bufs = 0`, `metal_arena_chunks = 0`); the next `/v1/chat/completions` reloads transparently in ~0.85s.

---

## 3. Plan & Prompt Contract (How to Describe Tasks)

### Lock a Shared System Prompt & Reuse Context for LCP Prefix Caching
`inkling serve` runs a **multi-slot Longest-Common-Prefix (LCP) KV + short-conv cache**:
- Slot 0 pins all leading `system` messages + effort header across batches (`prefix_cached: true`).
- Slots 1–3 cache completed multi-turn conversations, so follow-up turns or targeted repair retries reuse the entire prior prompt + response (up to 25× faster prefill!).
- Zero-RAM `4–6`-gram speculative decoding is enabled automatically on greedy Metal (`temperature: 0`), giving big speedups when refactoring/editing existing code (`80–100%` draft acceptance).

Reuse the **exact same `system` string** across all worker calls in a session:

```text
You are a precise local coding worker. Follow the exact signature, types, language version, and constraints given. Output ONLY the requested code or text with no markdown fences and no prose unless asked.
```

### Structure Every User Prompt Like a Spec
Include these 5 parts—omit nothing ambiguous:
1. **Context & target**: language/version, exact imports or existing types available.
2. **Exact signature**: function/class/file name and parameter/return types.
3. **Behavior & edge cases**: bullet list of required behavior, error cases, and boundaries.
4. **1–2 concrete examples**: `input -> output` so intent is unambiguous.
5. **Output format**: e.g. `Return only the function body` or `Return valid JSON matching {"ok": bool, "items": [str]}`.

### Choose Effort & Token Budgets Carefully
- `reasoning_effort: "none"` (default): boilerplate, tests, mechanical edits, summaries, formatting.
- `reasoning_effort: "minimal"` or `"low"`: tricky edge cases, regexes, small algorithms, SQL queries, bug fixes. (Reasoning arrives in `choices[0].message.reasoning_content`, final answer in `content`.)
- Avoid `"medium"` / `"high"` unless the task is genuinely gnarly—thinking tokens take real wall-clock time (~5 tok/s).
- Always set **`temperature: 0`** for code/JSON/tests, and set a tight **`max_tokens`** (`128`–`512`) so runaway output cannot stall the queue.

---

## 4. Calling the Worker

Use the bundled helper [ask_inkling.py](./scripts/ask_inkling.py) (zero extra dependencies, **live SSE streaming by default**, handles JSON escaping, timing display, `--out` / `--append` direct file writes, and `--strip-fences`):

```bash
# Write directly to a target file (recommended: keeps planner cloud context tiny!)
python3 ~/.gemini/config/skills/inkling-worker/scripts/ask_inkling.py \
  --effort none \
  --max-tokens 384 \
  --stats \
  --strip-fences \
  --out src/utils/env.py \
  --prompt "Python 3.12. Write function `parse_env_line(line: str) -> tuple[str, str] | None`. Strip whitespace; ignore blank lines and lines starting with '#'; split on first '='; strip optional matching single or double quotes around value; return None if no '=' or empty key. Output only the function."
```

- For multi-chunk files (300–600 lines), pass `--out path/to/file` on chunk 1 and `--out path/to/file --append` on chunks 2..N.
- Always set a generous shell timeout (`>= 300s`) so long prefill + generation calls finish cleanly without premature cancellation.
- You can also call `POST http://127.0.0.1:8080/v1/chat/completions` directly (OpenAI-compatible, supports `"stream": true` SSE, `"reasoning_effort"`, `"stop"`, `"seed"`, and returns `"timings": {"prefill_ms", "gen_ms", "tok_per_s", "prefix_cached", "prefix_matched_tokens", "spec_accepted", "spec_drafted"}`).

---

## 5. Review & Verification Protocol (Mandatory)

**Never paste Inkling's output directly without verifying it.** After every worker response:

1. **Format & API check**: strip any stray prose/fences; confirm every imported module, symbol, method, and type actually exists in the codebase (small models occasionally hallucinate helper names).
2. **Logic & edge-case check**: check empty inputs, `None`/nulls, off-by-one bounds, error paths, and resource cleanup against your spec.
3. **Integrate & run real checks**: apply the edit and run the project's actual compiler, typechecker, linter, and unit tests (`cargo test`, `pytest`, `blood test`, `tsc`, etc.).
4. **1-retry cap**: if verification fails, send Inkling **one** targeted repair prompt containing the exact failing snippet + exact compiler/test error message. If the second attempt still fails, take over and write the fix yourself—never burn multiple minutes retrying a task outside the model's weight class.

---

## 6. Overnight / Autonomous Batch Mode (Planner-Driven, Zero Cloud Quota Burn)

For large milestones or overnight runs where preserving cloud 5h quota matters, **do not keep a cloud agent awake in a live loop calling Inkling 30+ times**. Instead, split the work into a **contract-first planning phase** and an **offline local execution phase** driven by [run_queue.py](./scripts/run_queue.py):

### Phase 1 — Planner Setup (Cloud, ~10–20 min)
1. **Build the real scaffold & shared contracts first:** create the project layout, shared types/schemas/interfaces, route/module stubs, and executable acceptance checks so the baseline already compiles/runs.
2. **Choose delegation scope realistically for the stack:**
   - **High pass rate:** mainstream languages Inkling knows cold (Python, TypeScript, JavaScript, Go, SQL, HTML/CSS) — endpoints, schemas, components, helpers, validators, fixtures, unit/API tests.
   - **Moderate pass rate (provide compiling examples + exact signatures):** niche/newer/pre-alpha languages (e.g. Blood, Gleam, Zig) or unfamiliar frameworks — include a short compiling reference snippet inside each prompt and expect some tasks to quarantine for morning review.
   - **Keep in planner / morning review:** novel algorithms, deep systems internals (e.g. custom storage engines), security/crypto, and tricky cross-file integration glue.
3. **Write a stack-agnostic `tasks.json` queue** tailored to the project's actual toolchain and memory profile:
   - Each task specifies `id`, optional `depends_on`, `prompt` (or `prompt_file`), `out` (and optional `append` / `strip_fences`), `verify_cmd`, `max_tokens`, `effort`, and `max_retries` (default `1`).
   - **Automatic build-memory mode (`--profile auto|light|medium|heavy`, default `auto`):** `run_queue.py` inspects each task's `verify_cmd` automatically (explicit `pre_verify_memory` / `verify_env` always override):
     - **`heavy`** (`cargo`, `rustc`, `blood`, `cmake`, `clang++`, `gcc`, `swift`, `zig`, `make`, `docker`): `pre_verify_memory = "unload"`, `final_verify_memory = "unload"`, plus `CARGO_BUILD_JOBS=2`, `CMAKE_BUILD_PARALLEL_LEVEL=2`, `MAKEFLAGS=-j2`.
     - **`medium`** (`vitest`, `jest`, `vite`, `webpack`, `next`, `npm/pnpm/yarn/bun build`): `pre_verify_memory = "shrink"` (`1024 MB`), `final_verify_memory = "unload"`, plus `NODE_OPTIONS=--max-old-space-size=1024`.
     - **`light`** (`pytest`, `ruff`, `tsc --noEmit`, `go test`, plain scripts): `pre_verify_memory = "keep"`, `final_verify_memory = "shrink"` (`1024 MB`).
     - A harness or queue can force a mode with `--profile light|medium|heavy` (or `"profile"` in `tasks.json`), and `--dry-run` prints the exact resolved `mode->memory` + injected env vars for every task before running.

Minimal `tasks.json` example:
```json
{
  "cwd": ".",
  "base_url": "http://127.0.0.1:8080",
  "max_retries": 1,
  "max_swap_growth_mb": 512,
  "pre_verify_memory": "keep",
  "unload_on_finish": true,
  "final_verify_cmd": "pytest -q && npx tsc --noEmit",
  "final_verify_memory": "shrink",
  "tasks": [
    {
      "id": "formatters",
      "out": "src/utils/formatters.ts",
      "prompt": "...",
      "max_tokens": 384,
      "verify_cmd": "npx tsc --noEmit && npx vitest run src/utils/formatters.test.ts"
    },
    {
      "id": "heavy-build-step",
      "depends_on": ["formatters"],
      "out": "src/app/bundle_entry.ts",
      "prompt": "...",
      "pre_verify_memory": "shrink",
      "pre_verify_shrink_mb": 1024,
      "verify_env": { "NODE_OPTIONS": "--max-old-space-size=1024" },
      "verify_cmd": "npm run build"
    }
  ]
}
```

### Phase 2 — Offline Overnight Execution (Local Mac, 0 Cloud Tokens)
The Gemini install on this Mac links the skill and queue runner to the repository versions. Validate the DAG first (`--dry-run`), then run it locally against `inkling serve` (`--expert-cache-mb 0` so elastic resizing is active):

```bash
python3 ~/.gemini/config/skills/inkling-worker/scripts/run_queue.py tasks.json --dry-run
python3 ~/.gemini/config/skills/inkling-worker/scripts/run_queue.py tasks.json
# If interrupted or after fixing a blocker, resume skipping already-done tasks:
python3 ~/.gemini/config/skills/inkling-worker/scripts/run_queue.py tasks.json --resume
```

What `run_queue.py` guarantees automatically:
- **Clean quarantine:** if a task fails `1 + max_retries` attempts, the runner restores the exact previous file (or deletes a newly created broken file), marks it `blocked` with the full error log, skips transitive dependents, and keeps executing independent tasks.
- **Hardware watchdog.** The runner samples local macOS pressure, net swap usage, and cumulative swap-outs at startup, during generation and verification (including the final gate), and at phase boundaries. During active work it polls about every two seconds. Red pressure, unavailable host telemetry, or either swap measure exceeding `max_swap_growth_mb` halts the invocation. The default limit is 512 MiB. Zero permits zero growth. Swap counters are system-wide and each explicit resume starts a fresh measurement interval.
- **Build memory policy.** Choose `unload` for heavy native builds, including `final_verify_memory`. The runner requires the daemon to confirm the requested memory state before launching the command. A health stop terminates the active verifier process group and requests daemon unload. The runner saves a health halt before contacting the daemon for cleanup. A busy daemon can finish its current decode before processing unload. A shrink target of zero selects the model’s one-expert floor on daemons that report byte-accurate cache sizes. Use `--resume` after resolving the reported issue.
- **Morning handoff (`tasks.json.report.md`).** Inspect the halt reason, final verification result, sampled pressure, cumulative swap-outs, and net swap delta. The daemon footprint is sampled between tasks. Swap-out volume measures system paging and excludes ordinary compiler and filesystem writes.

---

## 7. Harness & Overnight Automation Precautions

When an external harness (shell wrapper, CI/cron runner, `/goal`, Claude Code, Codex, OpenCode, etc.) drives `inkling serve` + `run_queue.py` unattended, enforce these rules:

1. **Preflight host checks before launching:**
   - Start `inkling serve` with `--expert-cache-mb 0` (elastic guardian) and `--idle-timeout 600` (guarantees Metal buffers drop to `0 MB` even if the harness crashes).
   - Check `GET /health` (`vm_pressure == 1`) and `df -h /` (keep **>= 30–50 GiB** free on the SSD so NVMe wear-leveling and macOS VM headroom stay healthy).
   - Optionally snapshot `smartctl -a disk0 | grep "Data Units Written"` (if `smartmontools` is installed) before and after the run to verify exact physical SSD writes.
2. **Pick the right swap-out cap:**
   - `--max-swap-growth-mb 0`: strict zero-swap proof runs (halts on the first 16 KB page swapped out).
   - `--max-swap-growth-mb 64` (or `128`): recommended for unattended overnight runs — ignores stray macOS background daemon noise while still hard-capping swap writes to `< 0.12 GiB`.
3. **Respect `run_queue.py` exit codes (never blind-loop on exit `3`):**
   - `0`: all tasks passed (including `final_verify_cmd`).
   - `1`: queue completed with `>= 1` quarantined (`blocked`) task or failed `final_verify_cmd` → read `<queue>.report.md` and hand only the blocked items to the planner/user.
   - `2`: invalid `tasks.json` or bad arguments → fix queue spec before retrying.
   - `3`: **hardware health halt** (red pressure, swap cap hit, or unconfirmed `shrink`/`unload`) — Metal buffers were already unloaded; **do NOT auto-restart in a tight loop**. Stop and report `<queue>.report.md`, or only `--resume` after `vm_pressure` returns to `1` and RAM is freed.
4. **Sequential execution & clean shutdown:**
   - Never run two queues or parallel completion requests against the same `inkling serve` instance.
   - Keep `"unload_on_finish": true` (or call `POST /admin/unload` in the harness `trap`/`finally` block) so the Mac wakes up with `metal_live_bufs = 0` and `metal_arena_chunks = 0`.
