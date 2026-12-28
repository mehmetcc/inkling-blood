#!/usr/bin/env python3
"""Minimal zero-dependency streaming client for the local `inkling serve` OpenAI daemon."""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

DEFAULT_SYSTEM = (
    "You are a precise local coding worker. Follow the exact signature, types, "
    "language version, and constraints given. Output ONLY the requested code or "
    "text with no markdown fences and no prose unless asked."
)


def strip_markdown_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        nl = s.find("\n")
        if nl != -1:
            s = s[nl + 1 :]
        if s.endswith("```"):
            s = s[:-3]
        return s.strip() + "\n"
    return text


def main() -> int:
    p = argparse.ArgumentParser(description="Send a bite-sized task to local inkling serve")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    p.add_argument("--system", default=DEFAULT_SYSTEM, help="Keep identical across calls for KV prefix cache hits")
    p.add_argument("--prompt", default="", help="Task prompt (or pass via stdin if omitted)")
    p.add_argument("--out", default="", help="Write output directly to file (keeps planner stdout/context tiny)")
    p.add_argument("--append", action="store_true", help="Append to --out file instead of overwriting")
    p.add_argument("--strip-fences", action="store_true", help="Strip surrounding ```lang ... ``` fences before writing --out")
    p.add_argument("--effort", default="none", help="none|minimal|low|medium|high|0..0.99")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-stream", action="store_true", help="Disable SSE streaming (wait for full JSON)")
    p.add_argument("--show-reasoning", action="store_true", help="Print reasoning_content to stderr")
    p.add_argument("--stats", action="store_true", help="Print timings/prefix-cache stats to stderr")
    args = p.parse_args()

    prompt = args.prompt if args.prompt else sys.stdin.read()
    if not prompt.strip():
        print("error: empty prompt (pass --prompt or pipe stdin)", file=sys.stderr)
        return 2

    stream = not args.no_stream
    payload = {
        "model": "inkling-2-mini",
        "messages": [
            {"role": "system", "content": args.system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": args.max_tokens,
        "temperature": args.temp,
        "seed": args.seed,
        "reasoning_effort": args.effort,
        "stream": stream,
    }
    req = urllib.request.Request(
        args.url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.monotonic()
    try:
        resp = urllib.request.urlopen(req, timeout=300)
    except urllib.error.URLError as e:
        print(f"error: could not reach inkling serve at {args.url}: {e}", file=sys.stderr)
        return 1

    collected = []
    with resp:
        if not stream:
            data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            reasoning = msg.get("reasoning_content", "")
            content = msg.get("content", "")
            if args.show_reasoning and reasoning:
                print(f"[reasoning]\n{reasoning}\n[/reasoning]", file=sys.stderr)
            if args.stats and "timings" in data:
                t = data["timings"]
                u = data.get("usage", {})
                print(
                    f"[inkling] prompt={u.get('prompt_tokens')} comp={u.get('completion_tokens')} "
                    f"prefix_cached={t.get('prefix_cached')} prefill={t.get('prefill_ms')}ms "
                    f"gen={t.get('gen_ms')}ms ({t.get('tok_per_s', 0.0):.1f} tok/s)",
                    file=sys.stderr,
                )
            collected.append(content)
        else:
            # Live SSE streaming
            t_first = None
            chunks = 0
            in_reasoning = False
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    evt = json.loads(body)
                except json.JSONDecodeError:
                    continue
                delta = evt.get("choices", [{}])[0].get("delta", {})
                rc = delta.get("reasoning_content", "")
                cc = delta.get("content", "")
                if rc:
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks += 1
                    if args.show_reasoning:
                        if not in_reasoning:
                            sys.stderr.write("[reasoning]\n")
                            in_reasoning = True
                        sys.stderr.write(rc)
                        sys.stderr.flush()
                if cc:
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks += 1
                    if in_reasoning and args.show_reasoning:
                        sys.stderr.write("\n[/reasoning]\n")
                        sys.stderr.flush()
                        in_reasoning = False
                    collected.append(cc)
                    if not args.out:
                        sys.stdout.write(cc)
                        sys.stdout.flush()
            if in_reasoning and args.show_reasoning:
                sys.stderr.write("\n[/reasoning]\n")
                sys.stderr.flush()
            if args.stats:
                t_end = time.monotonic()
                ttft_ms = int(((t_first or t_end) - t0) * 1000)
                gen_s = max(t_end - (t_first or t_end), 1e-6)
                tps = chunks / gen_s if chunks > 0 else 0.0
                print(
                    f"[inkling] streamed {chunks} chunks | ttft={ttft_ms}ms | "
                    f"gen={int(gen_s * 1000)}ms (~{tps:.1f} tok/s)",
                    file=sys.stderr,
                )

    full_text = "".join(collected)
    if args.strip_fences:
        full_text = strip_markdown_fences(full_text)
    if full_text and not full_text.endswith("\n"):
        full_text += "\n"

    if args.out:
        parent = os.path.dirname(os.path.abspath(args.out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        mode = "a" if args.append else "w"
        with open(args.out, mode, encoding="utf-8") as f:
            f.write(full_text)
        n_lines = full_text.count("\n")
        print(f"wrote {n_lines} lines ({len(full_text)} bytes) -> {args.out}")
    elif not stream:
        sys.stdout.write(full_text)
    elif full_text and not collected[-1].endswith("\n"):
        sys.stdout.write("\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
