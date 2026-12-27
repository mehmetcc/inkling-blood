# Inkling 2 Mini inference review for Neon

The reviewer reported that Blood check, lint, and all 19 tests passed. The synthetic tests establish consistency between execution modes. Parity with an independent Inkling 2 Mini implementation remains unverified. The performance findings identify repeated work in the inference path. Production throughput has yet to be measured.

## P1 · Inference correctness

1. **Apply the checkpoint’s tokenizer rules** (`tokenizer.blood:65–70`). The encoder loads merge ranks but uses longest-prefix matching. If `b c` outranks `a b`, ranked BPE can encode `abc` as `a, bc` while the loop picks `ab, c`. The Unicode fallback also drops all but the first byte of an unmatched character. Implement the declared pre-tokenizer, byte mapping, and ranked merges. Compare exact prompt IDs with an independent tokenizer fixture before comparing logits.
2. **Decode the whole token sequence as bytes** (`tokenizer.blood:93–95`). Replacing only `▁` leaves byte-level pieces such as `Ġ` visible. Apply the inverse byte mapping, concatenate bytes from all pieces, then decode UTF-8. Verify spaces and a multibyte character split across IDs.
3. **Handle K-quant embedding rows** (`quant.blood:503–505`). The loader accepts `Q3_K` and `Q4_K`, but `load_row_typed` zero-fills their rows. Implement row decoding and compare with reference rows, or reject these embedding encodings at load time.
4. **Reject unsupported required tensor types** (`gguf_io.blood:308–313`). An unsupported type such as `Q6_K` becomes `Unknown` with zero byte size and a zero dot product. A mixed-quantization checkpoint can silently produce zero logits or lose an expert projection. Fail during loading and report the tensor name and original GGML type ID.
5. **Guard prompt length before prefill** (`main.blood:89–92`). A prompt longer than `--ctx` can overrun the allocated attention window. Count encoded IDs, including any added BOS, and reject an oversized prompt before forwarding its first token. Check both the exact-capacity and one-token-over cases.
6. **Validate on-disk tensor dimensions** (`model.blood:218–220`). Compare GGUF dimensions with the forward graph before `load_qmat` retains the bytes. A transposed nonsquare matrix can have the expected byte count, and a short matrix can be read past its rows. Validate expert tensors before computing per-expert strides.

## P2 · Loading, inference cost, memory, and CLI output

1. **Measure the opened GGUF** (`gguf_io.blood:257–260`). `lstat` gives the length of a symlink while `open` reads its target, causing premature EOF. Obtain the size from the opened file or follow the link when fetching its size. Verify that a checkpoint opens through a symlink.
2. **Share KV history across grouped query heads** (`model.blood:648–650`). Mini’s 24 query heads share 8 KV heads. The current loop decodes every KV channel for each query head. Decode each KV head’s slice once per position and reuse its window for the three associated queries on CPU and Metal.
3. **Keep Metal weight buffers resident** (`csrc/metal_bridge.m:182–185`). Each `newBufferWithBytes` call copies the full matrix, including the 463-million-weight output projection. Retain immutable pinned buffers across dispatches and tie expert-buffer lifetime to cache eviction.
4. **Skip intermediate vocabulary projections** (`model.blood:856–857`). During prefill, update KV and convolution state for every prompt token. Compute the 201024-by-2304 output projection only for the final prompt position. Compare final logits with the existing path.
5. **Reuse MoE routing storage** (`model.blood:448–451`). The five vectors in `select_top_k_experts` account for 240 temporary allocations across 48 layer visits per token. Move them to `ScratchBuffers` and reset their contents on each visit.
6. **Enforce the expert-cache limit for a single slab** (`expert_cache.blood:190–193`). Eviction can empty the cache and still admit a slab larger than `max_bytes`. Reject an insufficient budget with the minimum slab size, or account explicitly for a separate transient working buffer.
7. **Budget supplied checkpoints from actual sizes** (`main.blood:197–200`). The fixed 0.56-byte estimate undercounts F16 matrices by more than threefold. For a supplied GGUF, use indexed tensor sizes and the in-memory sizes of converted vectors. Keep the four-bit estimate for the no-file case.
8. **Include context-dependent scratch** (`config.blood:349–352`). Budget two `ctx_len * head_dim` float windows plus `ctx_len` scores using the dimensions from `scratch_new`. At 32768 tokens and head dimension 128, the windows alone consume 32 MiB. Include this allocation before computing the remaining expert-cache budget.
9. **Stop before appending EOS** (`main.blood:104–106`). Test the sampled ID before adding it to the displayed sequence. Verify that sampling EOS first yields an empty completion even when its vocabulary spelling is printable.

## Verification

Run `blood check` and `blood test` after edits. For tokenizer and inference parity, record the checkpoint, prompt, and independently generated expected IDs or logits. For performance changes, measure prefill and generation separately and record the model, backend, context length, and cache budget alongside the results.
