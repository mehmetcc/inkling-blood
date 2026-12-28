# Neon handoff for the overnight Blood queue

The worker skill, daemon changes, queue runner, and regression tests are in `c4da6da`. On the development Mac, Gemini’s installed `SKILL.md` and `scripts/run_queue.py` link to their repository counterparts. Update those links if you move the checkout.

## Running a milestone

Start the rebuilt daemon with `--expert-cache-mb 0` for adaptive cache sizing. A daemon started before the update needs a restart to report the cache floor in bytes. For heavy native builds, set both `pre_verify_memory` and `final_verify_memory` to `unload`. For a smaller check, use `shrink` with `pre_verify_shrink_mb: 0` to keep the model loaded at its minimum cache budget.

On the daemon’s Mac, run the installed entry point:

```sh
python3 ~/.gemini/config/skills/inkling-worker/scripts/run_queue.py tasks.json --dry-run
python3 ~/.gemini/config/skills/inkling-worker/scripts/run_queue.py tasks.json
```

Set the milestone’s `final_verify_cmd` to the project gate:

```sh
blood check && blood lint && blood test --engine native && blood build inkling.main -o ./inkling
```

## Reading a stop

- During generation and verification, the runner samples host memory pressure, net swap growth, and cumulative swap-outs. The default per-invocation limit is 512 MiB. Zero halts on any observed growth. These system-wide counters include activity from other applications and exclude ordinary build writes.
- Before a build configured to unload, the daemon must confirm the model is unloaded and both Metal counts are zero. For a loaded model, shrink confirmation uses the larger of the requested target and the model’s minimum expert slab, verified in bytes.
- A health halt restores an interrupted candidate and saves the reason in the queue’s adjacent state and report files before requesting cleanup. A late chat response cannot write the candidate. The daemon may finish its current decode before processing unload. The report records cleanup failures.
- A failed final gate keeps its command, output, and failure status if a later health check also trips. Exit code 3 signals the health halt. Once the cause is resolved, use `--resume` to retry pending work or the final gate. Each invocation starts a fresh swap baseline.

## Verification on the M3

The installed Gemini command passed a dry run and a one-token queue against the local UD-IQ4_XS checkpoint on a temporary daemon with a 128 MiB expert cache. A zero-target shrink returned the reported model floor of 5,474,304 bytes. Verification and the final gate passed, and unload left zero live Metal buffers and arena chunks.

All eight Python watchdog tests and 47 native Blood tests passed. Lint reported zero findings, and the CLI built successfully. Re-run the watchdog suite with `python3 -B tests/test_overnight_queue.py`. The live trial covered a short queue. Sustained overnight behavior on a full milestone remains unmeasured by that trial.
