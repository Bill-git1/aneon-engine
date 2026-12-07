# Changelog

## v0.1.0 — Initial public release

- Preserved upstream ane.cpp and ANE-LM attribution and history.
- Added a native ANE-first Qwen3.5-4B HTTP service with one resident session.
- Added streaming SSE, structured tool-call responses, request cancellation, queueing, context enforcement and usage reporting.
- Added exact-prefix reuse and chat checkpoints for attention KV plus DeltaNet recurrent and convolution state.
- Added memory-aware cache eviction, monitored benchmark harnesses and an optional OpenClaw agent template.
- Added the aneon CLI alias while retaining build/ane.cpp.
- Pinned build dependencies and documented tested M4 performance and limitations.

Verified context remains about 8K on the tested Qwen3.5-4B path. Two 12K probes passed; 16K–32K are not validated. The optional OpenClaw profile is conservative at 6K and may compact between turns.
