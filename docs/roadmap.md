# Roadmap

ANEon Engine aims to become a general-purpose Apple Neural Engine inference runtime while preserving the low GPU interference of the verified Qwen3.5-4B path. Items below are goals, not release claims.

## Near term

- Improve OpenClaw's fixed-prompt overhead and measure useful cross-turn prefix-cache hits without disabling compaction safeguards.
- Diagnose long-context retrieval beyond 8K with exact-template CPU comparisons and multiple seeds, needle positions and values.
- Reduce model loading and cache memory pressure while keeping one resident session stable.
- Improve uncached prefill through validated wider batches, fused operations and lower ANE dispatch overhead.
- Harden local service lifecycle, health checks, cancellation and logging.

## Model conversion and tuning

- Inspect Hugging Face architectures, tensor metadata, tokenizer and chat template before conversion.
- Build explicit architecture mappings and reject unsupported operators.
- Support original BF16/FP16 safetensors first; add compatible quantized MLX checkpoint importers only after numerical validation.
- Investigate INT8, INT4, palettization, mixed precision, recurrent-state precision and reusable compiled artifacts.
- Autotune on detected hardware for correctness, speed, memory headroom, GPU interference, power and thermal behavior.

## Longer term

- Validate Qwen4 when suitable checkpoints and architecture support are available.
- Expand context to 16K–32K only after retrieval and memory gates pass.
- Investigate speculative decoding, multi-session scheduling and idle model unloading.
- Design for future dual-ANE hardware without claiming untested M6 behavior.
- Explore larger models and MoE architectures, including Inkling.
- Consider optional hybrid GPU acceleration as an explicit mode, never a silent ANE fallback.

Phase 5 experiments belong on a development branch until conversion, a second checkpoint, sustained inference, API and OpenClaw checks all pass.
