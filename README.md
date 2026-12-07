# ANEon Engine

ANEon Engine runs supported language models through Apple's Neural Engine with a native macOS process. The current verified path is text generation with the original Qwen3.5-4B checkpoint on an M4 MacBook Air. It keeps one model resident and exposes a localhost OpenAI-compatible chat API.

ANE inference can leave the GPU available for the desktop and other apps. ANEon Engine uses private Apple Neural Engine APIs, so a macOS update can change compatibility. Tokenization, embeddings, norms, attention, recurrent state, sampling and other operations also use the CPU. There is no Metal inference fallback in the verified build.

Unlike MLX and typical Ollama configurations, this backend compiles model projections for the ANE and executes them through IOSurface-backed kernels. It is designed for low GPU interference and sustained local serving. It is not a general replacement for those runtimes: architecture support is narrow, startup takes about 40 seconds on the tested M4, and long-context correctness remains under investigation.

## Verified release scope

| Item | v0.1.0 status |
| --- | --- |
| Hardware and OS | MacBook Air M4, 16 GB unified memory, macOS 27.2.1 tested |
| Model | Original Qwen/Qwen3.5-4B safetensors, text only |
| Backend | Direct ANE kernels plus CPU assistance; no Metal linkage |
| Serving | One resident session; localhost HTTP, SSE, cancellation and FIFO queue |
| State reuse | Exact-token-prefix matching; attention KV and DeltaNet state checkpoints |
| Context | 8K retrieval validated in Phase 3; 12K passed two limited probes; 16K–32K unvalidated |
| OpenClaw | Optional 6K agent tested with conversation and a real read tool call |

Other Apple Silicon machines, Qwen model sizes, MLX checkpoints, INT4 and MoE models are not validated by this release. The upstream repository contains additional Qwen code and benchmarks; the table above describes ANEon Engine's tested deployment.

## Quick start

Place the checkout, model, build and cache on an external APFS volume. Replace the example volume path with your own.

~~~sh
export ANEON_ROOT=/Volumes/EXTERNAL/AI
mkdir -p "$ANEON_ROOT/cache/ane" "$ANEON_ROOT/cache/tmp" "$ANEON_ROOT/models"
git clone https://github.com/Bill-git1/aneon-engine.git "$ANEON_ROOT/aneon-engine"
cd "$ANEON_ROOT/aneon-engine"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DFETCHCONTENT_BASE_DIR="$ANEON_ROOT/cache/cmake"
cmake --build build --parallel 4 --target ane_cpp http_protocol_test
./build/http_protocol_test
./build/aneon --help
~~~

The build needs Xcode Command Line Tools, CMake 3.20 or newer, Git, a C++17 compiler and Rust/Cargo for the tokenizer dependency. Use an arm64 shell. The dependency fetch is pinned in CMake. The original ane.cpp executable remains available beside aneon.

Download the original checkpoint to the same external volume. A separate Hugging Face cache avoids internal-SSD growth.

~~~sh
export HF_HOME="$ANEON_ROOT/cache/huggingface"
hf download Qwen/Qwen3.5-4B --local-dir "$ANEON_ROOT/models/Qwen3.5-4B" --cache-dir "$HF_HOME"
~~~

A single generation:

~~~sh
cd "$ANEON_ROOT/aneon-engine"
ANE_INT8=1 ANE_PREFILL_BATCH=16 ANE_KV_CACHE_TOKENS=6144 ANE_CACHE_DIR="$ANEON_ROOT/cache/ane" TMPDIR="$ANEON_ROOT/cache/tmp" \
  ./build/aneon generate --model "$ANEON_ROOT/models/Qwen3.5-4B" --prompt "Answer in one sentence: What is the capital of France?" --max-tokens 48 --temp 0 --top-k 1 --top-p 1 --presence-penalty 0
~~~

The tested resident HTTP launcher sets the cache and session options, checks that the model directory is present, and binds the service to localhost. It defaults to port 8088 and a conservative 6,144-token KV allocation.

~~~sh
cd "$ANEON_ROOT/aneon-engine"
ANEON_MODEL_DIR="$ANEON_ROOT/models/Qwen3.5-4B" ANEON_DATA_DIR="$ANEON_ROOT/cache" ./scripts/run_aneon.sh
~~~

In another terminal:

~~~sh
curl --fail http://127.0.0.1:8088/health
curl --fail http://127.0.0.1:8088/v1/models
curl --fail http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b-ane","messages":[{"role":"user","content":"Reply with PING."}],"max_tokens":16,"temperature":0}'
~~~

Stop the service gracefully:

~~~sh
curl --fail -X POST http://127.0.0.1:8088/shutdown
~~~

The API supports streaming with stream: true, usage reporting, stop sequences, Qwen-template structured tool calls, context enforcement and cancellation on disconnect. See [API reference](docs/api.md). The server reports cache reuse and queue/cancellation counters, but is a single-session local service rather than a multi-user production gateway.

## Benchmarks on the tested M4

These are separate runs with different prompts and monitoring windows; do not combine their utilisation figures into one workload.

| Workload | Result |
| --- | --- |
| 980-second resident run, eleven 1,024-token responses | 11.56–11.93 generated tokens/s; 99.87% steady ANE activity; minimum 3.04 GB reclaimable headroom; zero steady swap-out |
| 8K two-turn cache comparison | 7,985 prompt tokens reused; cached prefill 2.16 s versus 139.45 s fresh; identical output token IDs; minimum 3.36 GB headroom |
| 4K-capacity HTTP integration | All 26 monitored API checks passed; 4.11% median steady GPU activity; minimum 3.36 GB headroom; clean exit |
| Optional 6K OpenClaw agent, two turns and read tool | Correct answer and tool execution; minimum 3.68 GB headroom; 1.87 GB swap growth; conversation compacted before the second turn |
| Installed OpenClaw Gateway, fresh 6K read-tool turn | Real `read` call and correct fixture value; minimum 3.52 GB headroom; 94.7% peak ANE activity; zero median steady swap-out |
| Installed Gateway, simple two-turn conversation | Correct `PING` then `PONG`; second turn 143.6 s; minimum 2.24 GB headroom; zero median steady swap-out |

Swap growth can occur during loading and use. The monitored runs reported responsive process-launch probes; the intended operating target is roughly 3 GB reclaimable headroom. Wider context and fuller OpenClaw tool sets can use substantially more memory. The installed Gateway's file-tool follow-up timed out at both 200- and 300-second turn deadlines after a correct first turn; see [OpenClaw integration](docs/openclaw.md) and [benchmark methods](docs/benchmarks.md).

## Weights and execution precision

The downloaded checkpoint is BF16 safetensors. With ANE_INT8=1, the runtime quantizes supported projection weights to per-row INT8 constants for compilation and reconstructs FP16 tensors inside the ANE graph for convolution. This reduces stored constant size; it does not mean every operation runs in INT8 or that runtime memory equals the on-disk weight size. CPU tensors and float state remain resident where required. The model directory and compiled artifacts can each consume multiple gigabytes.

## Documentation

- [Installation and clean build](docs/installation.md)
- [Model support and context limits](docs/model-support.md)
- [Architecture and memory](docs/architecture.md)
- [HTTP API](docs/api.md)
- [OpenClaw integration](docs/openclaw.md)
- [Optional macOS managed service](docs/service.md)
- [Benchmarks](docs/benchmarks.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Roadmap](docs/roadmap.md)
- [Contributing](CONTRIBUTING.md), [security policy](SECURITY.md), [changelog](CHANGELOG.md)
- [Development evidence](IMPLEMENTATION.md)

## Attribution and licence

ANEon Engine is a fork of [skyfallsin/ane.cpp](https://github.com/skyfallsin/ane.cpp), itself derived from [johnmai-dev/ANE-LM](https://github.com/johnmai-dev/ANE-LM). Upstream authorship and the MIT licence are retained. The build fetches nlohmann/json (MIT) and tokenizers-cpp (Apache-2.0, including its own dependencies). See [licence notes](docs/installation.md#third-party-licences). Model weights have their own terms and are downloaded separately; this repository does not distribute them.
