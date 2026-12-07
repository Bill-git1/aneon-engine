# Contributing

ANEon Engine is an upstream-derived macOS ANE runtime. Keep changes modular so upstream fixes remain mergeable, and preserve original copyright notices.

For a code change, build in an arm64 Release configuration, run build/http_protocol_test, check build/aneon --help and verify there is no Metal inference linkage. Changes to model math, batching, state reuse or conversion require a trusted numerical reference, deterministic token comparison and monitored sustained inference. Include the checkpoint, prompt lengths, sampling settings, context allocation, hardware, OS, memory pressure and paging in performance reports. Do not infer correctness from fluent output alone.

For a new architecture, provide an explicit tensor/operator mapping and reject unsupported checkpoints. Avoid downloading model weights into the repository or committing compiled kernels, caches or private logs. Public examples must use generic paths and no credentials. OpenClaw examples should be separate optional agents and must not alter a user's default model.

Open a focused issue or pull request with a reproducible failure or measured improvement. Avoid large benchmark artifacts in Git; attach sanitized aggregate results and describe where private raw evidence is retained.
