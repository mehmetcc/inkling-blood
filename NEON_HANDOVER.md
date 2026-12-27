# Inkling inference handover

The second review raised 12 findings. The parent commit, `1d1c2ee`, preserves Neon's implementation before this round. The next commit contains the fixes and this handover. Both commits are in `inkling-history.bundle`. The original working directory had no Git repository, and the environment prevented creating its .git directory. To inspect the history in a fresh checkout, run `git clone inkling-history.bundle inkling-reviewed`.

## What changed

| Review finding | Implementation and verification |
| --- | --- |
| UTF-8 special-token matching | The encoder compares a prefix at a known character boundary. A regression covers twelve ASCII characters followed by é with a 13-byte special token in the vocabulary. |
| Checkpoint pre-tokenizer | Loading selects GPT-2 or Inkling/o200k Unicode splitting from GGUF metadata and reports unsupported byte-level declarations. Inkling also recognizes a whole vocabulary piece before applying merges. An independent tiktoken fixture covers contractions, punctuation, Unicode and a four-digit run. |
| Duplicate Metal weight allocations | Cache admission reserves space for each supported GPU matrix and its host bytes. Resident counters charge successful registrations. The GGUF budget command accepts `--backend metal`. Its estimate reserves both copies for eligible weights. |
| Float tensor axes | Every flattened float tensor is checked against its expected GGUF axes before reading. The router regression swaps its axes while preserving its element count. |
| Partial quantization blocks | Common tensor validation rejects a row whose innermost dimension cannot hold an integral number of blocks. The regression covers a 64-column Q4_K matrix. |
| Failed Metal loads | A loading transaction records handles and releases them on error. The completed model owns them on success. The CLI installs its cleanup immediately after loading. |
| Concurrent Metal dispatches | Initialization runs once. The registered and one-shot paths serialize the full GEMV using the same queue lock, including scratch allocation, input copy, GPU completion and output copy. |
| Grouped KV decoding | Each head reads only its byte range or the quantization blocks intersecting it. The decoder accounts for a head starting partway through a block. |
| Streaming feasibility | The GGUF budget sums gate/up and down storage for one expert in each layer and uses the largest such sum for admission. The average remains available for occupancy estimates. A test checks the exact limit and one byte below. |
| Malformed UTF-8 | Lossy decoding checks scalar ranges and preserves valid text on either side. Tests cover overlong sequences, surrogates and an incomplete sequence. |
| Repeated BPE merges | Each pass merges every nonoverlapping occurrence of the chosen pair, preserving rank order. Different ranks can still require separate passes. |
| First-token EOS | The regression runs the production inference path on a deterministic synthetic GGUF configured to emit a printable EOS first. It checks the decoded completion used for CLI output. |

## Reproducing the checks

Run `blood check`, `blood test --engine native`, `blood lint`, and `blood build`. All 31 tests passed on this host. The CLI smoke test ran the synthetic model on CPU. The Metal smoke test also selected CPU fallback here.

The fixture in `tokenizer_tests.blood` uses tiktoken's GPT-2 and o200k patterns with a small, inspectable vocabulary. For the prompt `it's!!é1234`, the expected IDs are 256, 257, 259, 260, 262 for GPT-2 and 258, 259, 260, 261, 52 for Inkling's rules. Full production checkpoint token IDs and logits still need an independent comparison.

## Remaining verification for Neon

- On a Metal-capable host, confirm that `./inkling selftest --backend metal` reports Metal. Run overlapping GEMVs with distinct inputs and compare both outputs with CPU. Repeat a load that fails after registration and check that live Metal allocations return to baseline.
- With a local checkpoint, compare `./inkling budget model.gguf --backend metal` against sustained process memory and peak allocation during prefill and generation. Report context length, cache size, and checkpoint encoding. The budget is an estimate of model allocations. System swap and driver overhead need runtime measurements.
- Compare prompt IDs first, then logits on identical IDs. Include contractions, punctuation runs, whitespace, mixed scripts, and special tokens. The previous review is in `NEON_REVIEW.md`.
