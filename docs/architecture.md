# Architecture

ANEon Engine compiles supported model projections into Apple Neural Engine programs using private APIs. IOSurface-backed buffers carry input and output tensors across dispatches. A native process manages tokenization, prompt formatting, sampling and a single resident Qwen3.5-4B inference session.

## Execution path

The tested model mixes full-attention layers with Gated DeltaNet recurrent layers. ANE kernels handle compiled projection and feed-forward work; CPU code handles embedding lookup, normalization, attention/KV updates, RoPE, DeltaNet state operations, sampling and some glue. The program does not link Metal for inference. A separate GPU runtime is not silently selected if ANE compilation fails.

With ANE_INT8=1, source BF16 projection weights are quantized to per-row INT8 constants for compilation. The graph's blockwise shift/scale creates FP16 weights for convolution. This is weight-storage compression, not end-to-end INT8 arithmetic. Runtime allocations can remain much larger than the compressed constants.

## Model lifetime and cache

The HTTP mode loads model weights and compiles or reuses ANE programs once, then serves requests from one session at a time. The scheduler queues requests in arrival order. Exact token-prefix matching controls reuse. A Qwen chat checkpoint stores the populated attention KV entries, DeltaNet recurrent state, convolution state and logits before the final assistant header. Edited messages, changed system instructions, changed tools, shortened histories and unrelated prompts invalidate or bypass that state. Interrupted generation invalidates partial state.

The server reports reused and newly prefetched prompt tokens in ane_cache and cache counters in /health. At a response boundary it can evict retained state when reclaimable headroom falls below its threshold. This is a protective heuristic, not a guarantee that macOS will avoid swap; monitor paging and responsiveness during large workloads.

## Context and prefill

ANE_PREFILL_BATCH controls W-lane prompt batching. Width 16 was chosen for the tested long-context M4 path; width 32 reached higher short-prompt throughput but had a failed 8K memory-pressure run. Wider batches can change memory use and numerical behavior. The user-visible context capacity is governed by ANE_KV_CACHE_TOKENS and enforced on the HTTP request's prompt plus requested completion.

The 8K exact-retrieval and cached-chat tests passed. Two 12K prompts passed but 16K is not deployment-ready. The same 16K adjacent-row retrieval error appeared in a CPU-only Q8_0 reference, so that case does not prove an ANE-specific cache bug.

## Deployment boundaries

The tested service binds 127.0.0.1, has one session, and uses no Metal inference fallback. It is intended for a local trusted machine. Private ANE APIs may change between macOS versions. Hardware beyond the tested M4, including future dual-ANE systems, needs separate validation.
