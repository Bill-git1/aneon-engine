# Installation

## Tested environment

ANEon Engine v0.1.0 was validated on a MacBook Air M4 with 16 GB unified memory, macOS 27.2.1 and the macOS 27.2 SDK. It uses private Apple Neural Engine APIs. Other hardware and OS combinations may work, but are not validated by this release. Keep SIP enabled. No Metal inference fallback is provided.

Use an arm64 terminal and install Xcode Command Line Tools, CMake 3.20+, Git and Rust/Cargo. The tokenizer dependency builds a Rust library. A working Hugging Face CLI is needed only to download the model. These checks should succeed:

~~~sh
uname -m
xcode-select -p
cmake --version
git --version
cargo --version
hf download --help
~~~

The expected architecture is arm64. Install missing tools through their normal vendor packages. On Homebrew, CMake and Rust can be installed with brew install cmake rust; install the Hugging Face CLI in an external-volume virtual environment if internal storage is tight.

## External-volume layout

The example layout below keeps checkout, dependency source, build, model and caches on the same external APFS volume. Do not use a mount path that disappears and is silently recreated on the internal disk.

~~~text
/Volumes/EXTERNAL/AI/
  aneon-engine/
  models/Qwen3.5-4B/
  cache/cmake/
  cache/ane/
  cache/tmp/
  cache/huggingface/
~~~

~~~sh
export ANEON_ROOT=/Volumes/EXTERNAL/AI
test -d /Volumes/EXTERNAL
mkdir -p "$ANEON_ROOT/cache/ane" "$ANEON_ROOT/cache/tmp" "$ANEON_ROOT/models"
git clone https://github.com/Bill-git1/aneon-engine.git "$ANEON_ROOT/aneon-engine"
cd "$ANEON_ROOT/aneon-engine"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DFETCHCONTENT_BASE_DIR="$ANEON_ROOT/cache/cmake"
cmake --build build --parallel 4 --target ane_cpp http_protocol_test
./build/http_protocol_test
./build/aneon --help
~~~

The build creates both build/ane.cpp and a build/aneon symlink. The first CMake configure fetches pinned source dependencies and needs network access. The first model run compiles ANE programs and can take longer than later starts.

## Model download

Use the original Qwen3.5-4B safetensors checkpoint. It is separate from this source repository.

~~~sh
export HF_HOME="$ANEON_ROOT/cache/huggingface"
hf download Qwen/Qwen3.5-4B --local-dir "$ANEON_ROOT/models/Qwen3.5-4B" --cache-dir "$HF_HOME"
test -f "$ANEON_ROOT/models/Qwen3.5-4B/config.json"
test -f "$ANEON_ROOT/models/Qwen3.5-4B/model.safetensors.index.json"
~~~

The original checkpoint needs roughly 9 GB of storage, plus compiled artifacts, build dependencies and temporary space. Leave ample free space on the external volume. The project does not distribute model weights.

## Run

For the tested single-session service, use the launcher:

~~~sh
cd "$ANEON_ROOT/aneon-engine"
ANEON_MODEL_DIR="$ANEON_ROOT/models/Qwen3.5-4B" ANEON_DATA_DIR="$ANEON_ROOT/cache" ./scripts/run_aneon.sh
~~~

Set ANEON_PORT for another localhost port or ANEON_CONTEXT_TOKENS for a deliberately tested capacity. The default of 6,144 tokens is conservative for the optional OpenClaw agent. The launcher exits if the model or executable is unavailable. It does not copy model files or caches to the internal SSD.

For direct CLI use, set ANE_INT8=1, ANE_CACHE_DIR and TMPDIR explicitly, then run build/aneon generate or build/aneon tokenize. The older build/ane.cpp command remains compatible. See the [README](../README.md) for a complete generation example.

## Clean-checkout verification

Run configure and build in a new checkout and a new build directory on the external volume. Do not point the clean-checkout build at an existing build tree. Run the protocol test and help command before loading the full model. The release process also validates the live ANE service and a short deterministic response separately.

## Third-party licences

The original ANE-LM code and upstream ane.cpp fork are MIT licensed; the root [LICENSE](../LICENSE) preserves John Mai's notice. The vendored Jinja code arrived through that upstream tree. CMake fetches nlohmann/json v3.11.3 under MIT and tokenizers-cpp at a pinned commit under Apache-2.0. tokenizers-cpp brings its own tokenizer, SentencePiece and Abseil dependencies with their upstream notices. Model weights and tokenizer assets have separate model-repository terms. Do not bundle the model checkpoint into a source release.
