# Model support and context limits

## Validated checkpoint

ANEon Engine v0.1.0 is validated with the original Qwen/Qwen3.5-4B text checkpoint in BF16 safetensors form. The runtime uses the model's tokenizer and Qwen chat template. The tested deployment enables per-row INT8 weight constants for ANE compilation and a width-16 prefill setting.

The repository also contains upstream Qwen3 and broader Qwen3.5 code paths. They have not passed this release's M4 correctness, memory and sustained-serving gates. GGUF is used only by a CPU reference implementation in the benchmark work and is not an ANEon model input.

| Context | Evidence | Deployment claim |
| --- | --- | --- |
| Up to about 8K | Three different exact-value retrieval prompts, CPU reference comparisons and chat-cache equivalence checks | Validated for the tested Qwen3.5-4B path, within the allocated KV capacity |
| About 12K | Two seeded three-value retrieval probes passed | Limited evidence only |
| About 16K | One probe passed; one returned an adjacent row's value. The same exact-template CPU Q8_0 reference made that error. | Not validated |
| 24K and 32K | Prompt inputs prepared, inference deferred | Not validated |

Setting ANE_KV_CACHE_TOKENS above 8K only changes allocation. It does not certify quality at that length. The HTTP server rejects any request for which prompt tokens plus max_tokens exceed its configured capacity.

## Precision and memory

The source checkpoint is BF16. The tested INT8 option quantizes ANE projection constants per output row, then the compiled ANE graph reconstructs FP16 weights for convolution. CPU operations and recurrent/attention state use their own floating-point representations. Compressed constant storage is not a bound on runtime memory: compiled programs, mapped source tensors, IOSurfaces, KV state, snapshots, tokenizer data and macOS compiler workspaces all matter.

The 16 GB M4 test machine held roughly 3 GB or more reclaimable headroom in the sustained and 6K OpenClaw runs. An 8K OpenClaw two-turn workload dipped to 1.76 GB and grew swap substantially even though it completed. Start with one session and the 6K OpenClaw profile.

## Compatibility rules for future models

A new checkpoint needs explicit architecture mapping, tensor-shape and operator checks, tokenizer/chat-template validation, numerical comparison against a trusted reference, sustained memory monitoring and an ANE-only production path. MLX packaging alone does not imply compatibility. Qwen4, other Qwen sizes and MoE models are roadmap work.
