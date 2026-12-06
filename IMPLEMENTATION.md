# Native ANE Qwen implementation log

Updated: 2026-12-06 (Europe/London)

The requested `/path/to/aneon-project` path is a symlink to the writable
external-SSD workspace `/path/to/aneon-project`. OpenClaw has not
been changed.

## Source and dependencies

- Upstream: `skyfallsin/ane.cpp`, cloned at `b87bf57356c26025853a60cddfe4b58784ee4fda`.
- CMake, nlohmann/json, tokenizers-cpp, SentencePiece, Abseil and Rust tokenizer
  dependencies build from the external SSD. CMake is installed under `tools/`;
  CMake FetchContent, Cargo, Go and pip caches are under `cache/`.
- The upstream main branch has no selectable INT8 implementation, despite INT8
  benchmark figures in its README. Commit `4296783` from its research branch
  was cherry-picked and adapted here; the research branch's Metal prefill code
  was not included.

## Native build and inference path

- `build/ane.cpp` is a native ARM64 Mach-O executable.
- It links Foundation, IOSurface, Accelerate and Objective-C. There is no
  Metal framework linkage. The runtime explicitly opens the private
  `AppleNeuralEngine.framework` and dispatches kernels through it. CPU handles
  embeddings, normalization, attention and sampling.
- FP16 and INT8 ANE matmul, fused projection, output projection and FFN
  kernels compiled and evaluated correctly on the M4 using the small probe in
  `tests/ane_int8_smoke.cpp`.
- macOS 27.2.1 rejected ANE bundles until their files were visible at the
  native per-user temporary path. The runtime now keeps bytes on the external
  SSD and creates a small symlink in the native temporary directory.
- macOS 27.2.1 also rejected the research INT8 bundles with multiple weight
  files. The runtime now packs weight chunks into one file and updates the MIL
  offsets before compilation. The small INT8 probe passes.
- The research branch's default direct `_ANEClient` evaluation crashed on this
  OS. Daemon evaluation works and is now the default.

## Model and memory

- Original checkpoint: `Qwen/Qwen3.5-4B`, two BF16 safetensors shards totaling
  about 9.3 GB, plus tokenizer/config files, under `../models/Qwen3.5-4B/`.
- The transfer is in progress. Inference has not yet been run against the full
  checkpoint.
- Qwen3.5-4B ties embeddings and output head. The runtime now keeps the
  checkpoint's file-backed BF16 mapping instead of allocating a 2.5 GB F32
  copy; embedding rows are converted on use. A BF16 CPU output-head fallback
  remains available if ANE output-head evaluation fails.
- Current upstream Qwen3.5 code has a 2,048-token rolling KV cache and a
  4,096-position RoPE table. The initial prompt and generation are kept well
  below 2,048 tokens. Longer context is a separate milestone.
- The first run uses one generation session and `ANE_PREFILL_BATCH=1`.

## Measured probe and telemetry

| Check | Result |
| --- | --- |
| INT8 64×64 ANE matmul | 64.000 expected; maximum error 0.000 |
| INT8 fused three-projection | 64.000 expected |
| INT8 output projection | 64.000 expected |
| INT8 fused FFN | 0.727, in expected range |
| ANE power, idle | 0 W (rootless `aneperf` sample) |
| ANE power, eight-second probe | 0.6685 W |
| GPU power, same probe | 0.5175 W |

`aneperf`'s M4/macOS 27 compute-utilization percentage channel reported zero
even while ANE power rose. ANE power and successful private-framework kernel
execution are the available proof of ANE activity; a trustworthy percentage
has not yet been obtained. `powermetrics` requires an administrator password
on this machine. The benchmark script logs ANE/GPU telemetry, process CPU and
RSS, memory pressure, swap and thermal status, and terminates inference if
free memory falls below 10%, swap rises more than 3 GB by default, or macOS reports a
thermal warning.

## Qwen inference and benchmarks

The original checkpoint download completed on 2026-12-06. The cold run loaded
all 96 layer kernels and four ANE output-head chunks in 44.6 seconds, but the
initial 512 MB swap cutoff stopped generation after the text `The capital of`.
It measured 99.6% peak ANE compute utilization, 1.326 W ANE peak power, and
GPU activity below the pre-run baseline. The cold-run telemetry is in
`../benchmarks/qwen35-4b-20261206-100958.json`. The user relaxed the swap
limit; the next run uses a 3 GB increase cutoff. Run the bounded benchmark with:

```sh
python3 scripts/benchmark_qwen35_4b.py --tokens 48
```

`scripts/run_qwen35_4b.sh` sets INT8, daemon ANE evaluation, a single prefill
lane and external caches. Benchmark logs and JSON telemetry go in
`../benchmarks/`. A short cold run will precede a warm sustained run if memory
and swap stay within bounds.

## Remaining initial checks

- Generate a correct Qwen response and measure cold/warm startup, prompt
  processing and generation speed.
- Record ANE/GPU/CPU, memory, swap, thermal and desktop-responsiveness
  observations during sustained generation.
- Keep OpenClaw unchanged until a persistent OpenAI-compatible server is
  independently ready and tested.
