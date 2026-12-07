# ANEon Engine implementation log

Updated: 2026-12-07 (Europe/London)

Development uses an external APFS workspace for the checkout, model weights,
build artifacts and caches. The original OpenClaw configuration was left
unchanged through the isolated Phase 4 tests.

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
- Both original shards are complete and match the model index: 5,329,398,688
  and 3,990,429,408 bytes, with 738 tensors.
- Qwen3.5-4B ties embeddings and output head. The runtime now keeps the
  checkpoint's file-backed BF16 mapping instead of allocating a 2.5 GB F32
  copy; embedding rows are converted on use. A BF16 CPU output-head fallback
  remains available if ANE output-head evaluation fails.
- The initial upstream Qwen3.5 code had a 2,048-token rolling KV cache and a
  4,096-position RoPE table. Phase 2 makes full-attention KV capacity
  configurable through 8,192 tokens and bounds checks long requests.
- The first run used `ANE_PREFILL_BATCH=1`; the current 4B runner defaults to 4.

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
| Cold 4B ANE model initialization | 44.624 s; 96 kernels compiled plus four output-head chunks |
| Warm 4B ANE model initialization | 40.441 s; 96 layer kernels loaded from cache |
| Warm 4B Qwen response | `The capital of France is Paris.` |
| Warm prompt processing | 24 tokens; 6.140 tokens/s |
| Warm generation | 7 tokens; 11.991 tokens/s |
| Warm ANE peak | 91.35% compute utilization; 1.278 W |
| Warm GPU at ANE peak | 42.06% active; 1.156 W (baseline 35.09%; 0.950 W) |
| Warm memory and swap | 20% minimum free; 4,285.6 MB additional swap before safety stop |

The tiny probe's percentage counter reported zero even while ANE power rose;
the full 4B generation reached 91.35% on the same counter. The compiled
executable has no Metal linkage, and GPU activity did not saturate during the
ANE peak. `powermetrics` requires an administrator password on this machine;
rootless `aneperf` supplied the ANE/GPU samples instead. The initial benchmark
script used a fixed swap cutoff; Phase 2 replaced it with a pressure, paging,
disk, thermal and process-stall monitor. The initial warm run showed no
thermal warning at its ANE peak.

## Qwen inference and benchmarks

The cold run loaded all 96 layer kernels and four ANE output-head chunks, but
the initial 512 MB swap cutoff stopped generation after `The capital of`. It
measured 99.6% peak ANE compute utilization and 1.326 W peak ANE power. The
warm run generated the complete Paris answer and printed its timing summary,
then the 3 GB swap cutoff terminated the process; its sample interval observed a 4.3 GB
increase before termination. Neither run exited cleanly. Raw logs and JSON:
`../benchmarks/qwen35-4b-20261206-100958.{log,json}` and
`../benchmarks/qwen35-4b-20261206-101441.{log,json}`. Run the bounded
benchmark with:

```sh
python3 scripts/benchmark_qwen35_4b.py --tokens 48
```

`scripts/run_qwen35_4b.sh` sets INT8, daemon ANE evaluation, four-lane prefill
and external caches. Benchmark logs and JSON telemetry go in `../benchmarks/`.

## OpenClaw integration

- Keep OpenClaw unchanged until a persistent OpenAI-compatible server is
  independently ready and tested.

## Phase 2: sustained testing setup

The first 4B trace shows reclaimable headroom falling from 9.4 GB to 3.2 GB
while the model loaded; swap growth accelerated around the end of ANE kernel
loading and first inference.
The process RSS peaked at 2.9 GB, so RSS alone misses the ANE service and
system-wide pressure. The source already maps the BF16 safetensors shards and
keeps the tied embedding/head file backed. DeltaNet's CPU projection and
convolution weights remain resident as FP32; the ANE bundles store quantized
weights, but their resident representation still needs direct measurement.
`serve` already keeps a model and session pool
resident, but its default of four sessions is inappropriate for the 16 GB M4.

The benchmark monitor now records reclaimable memory headroom, compressor
occupancy and compression rate, page-out and swap-in/out rates, swap usage,
process RSS/CPU, root-volume space, ANE/GPU power and activity, and thermal
status. It allows 75 seconds for initialization and 12 seconds after readiness
for paging to settle, while still stopping after two critical (<1 GB) headroom
samples. During inference, it stops after three
consecutive samples below 3 GB headroom or above 64 MB/s of paging, or when
root-volume free space falls below 3 GB. Swap growth is recorded, not used as
a fixed termination trigger. These thresholds are conservative starting
points for measured adjustment, not a claim that sustained inference is safe.

The first 128-token hash-table prompt with the revised monitor and original
shard lifetime stopped during prefill: the 51-token prompt had not finished,
and paging exceeded 64 MB/s for three samples. At the stop, minimum headroom
was 3.04 GB and swap had risen 4.88 GB. Raw evidence:
`../benchmarks/qwen35-4b-20261206-151210.{log,json}`.

After ANE kernel loading, Qwen3.5 now releases checkpoint shards that do not
contain the CPU embedding or output-head weights. For the 4B checkpoint, this
unmaps the second 3.99 GB shard while retaining the first shard with its tied
embedding/head. The same 51-token prompt then completed and generated 128
tokens, with a clean exit: prefill 8.462 tokens/s, generation 11.814 tokens/s,
40.892 s model initialization, 3.20 GB minimum reclaimable headroom, and
0.95 GB swap growth during that run. Paging spiked to 496 MB/s during the
load-to-inference transition, then fell to near zero for most generation
samples. Different starting swap and system cache states mean these runs are
not a controlled memory-savings measurement; the release itself and the
completed run are verified. Raw evidence:
`../benchmarks/qwen35-4b-20261206-151430.{log,json}`.

The existing Qwen3.5 batched prefill path was enabled at four tokens per ANE
dispatch in the 4B runner. On the same 51-token prompt and 128-token greedy
generation, prefill rose from 8.462 to 14.684 tokens/s (1.74×); the generated
text was byte-for-byte identical. Generation stayed at 11.852 tokens/s, the
process exited cleanly, and minimum reclaimable headroom was 3.20 GB.
The two runs started with different system cache/swap states, so the measured
0.72 GB swap growth and lower GPU activity are observations rather than
attributed effects. Raw evidence:
`../benchmarks/qwen35-4b-20261206-151625.{log,json}`.

The existing loopback `serve` mode now accepts a local shutdown request and
joins its scheduler before releasing the model. `scripts/run_qwen35_4b.sh`
selects this mode with `ANE_MODE=serve`, limits it to one reusable session,
and keeps the same external cache and INT8 settings. The benchmark script can
exercise the resident server under the same system monitor with `--server`.
Five consecutive 51-prompt/128-generation-token requests completed with one
42.7 s startup and a clean server exit. All outputs were identical. Prefill
was 14.95 tokens/s on the first request and 27.26–28.76 tokens/s on requests
2–5; generation was 12.11–12.23 tokens/s. Minimum reported headroom was
3.36 GB; swap rose 1.09 GB across the entire 107 s run and paging did not
remain above the 64 MB/s threshold. Raw evidence:
`../benchmarks/qwen35-4b-20261206-151931.{log,json}`.

The resident server also completed progressive 256, 512 and 1024-token
requests on a 63-token distributed-systems prompt. Each response reached its
requested length; the shorter responses are exact prefixes of the longer
ones. Generation rates were 11.85, 11.99 and 11.80 tokens/s. After the
initial request, prefill was 26.98–27.70 tokens/s and time to first token was
2.30–2.35 s. Across the 203.8 s run, steady sampled ANE utilization was
99.84%, GPU activity 15.55%, CPU 11%, headroom 3.52 GB and swap-out rate
0 MB/s. Peak paging during loading was 577.65 MB/s, then settled. The server
exited cleanly. Raw evidence:
`../benchmarks/qwen35-4b-20261206-152309.{log,json}`.

The monitor additionally samples process-launch latency using a trivial local
command and stops after three samples over one second, or after three missing
memory-headroom readings. This is a limited system-stall proxy; it cannot by
itself establish desktop or OpenClaw responsiveness.

The extended resident run completed eleven consecutive 1024-token requests:
980.33 seconds of active request time and 1023.57 seconds including startup
and shutdown. Every request generated the full 1024 tokens, all outputs were
identical, and the server exited cleanly. Generation stayed within
11.56–11.93 tokens/s. Later requests had 27.18–28.25 prefill tokens/s and
2.24–2.33 seconds to first token. Minimum headroom was 3.04 GB; steady
headroom was 4.16 GB, steady swap-out rate 0 MB/s, ANE activity 99.87%, GPU
activity 13.55%, CPU 11%, ANE power 1.34 W, and GPU power 0.41 W. The
process-launch latency proxy's steady median was 1.94 ms. Swap rose 1.57 GB
overall and stabilized. The user observed both macOS and OpenClaw remaining
responsive during this run. Raw evidence:
`../benchmarks/qwen35-4b-20261206-152803.{log,json}`.

An in-run `vmmap -summary` snapshot found 3.9 GB of swapped Foundation
regions, 77 MB resident IOSurfaces, a 3.9 GB Neural Engine *reserved virtual*
region, and a 5.0 GB mapped-file range with only 4.4 MB resident. The
Foundation total is consistent with ANE model data held in the client, but
`vmmap` does not identify its individual allocation owners. The reserved ANE
range is not 3.9 GB of physical memory. Raw snapshot:
`../benchmarks/vmmap-qwen35-4b-sustained-20261206-1538.txt`.

Further source inspection found that the resident server allocated an unused
default session in addition to its explicit session, and reset zeroed all
full-attention KV pages even though the cache length alone controls which
entries are read. The server now skips the default session and resets KV
lengths without touching unused pages. The model also remaps only the tied
BF16 embedding/head tensor after ANE loading and closes both original shard
mappings. For 4B, the retained tensor range is 1271.4 MB. The KV capacity is
configurable with `ANE_KV_CACHE_TOKENS` (128–8192; default 2048), with explicit
bounds checks instead of silently rolling past the chosen full-attention
context. A two-request, 128-token server regression run returned the exact
prior greedy output both times and exited cleanly; minimum headroom was
3.52 GB and steady swap-out rate 0 MB/s. This verifies the new pointer and
session lifetimes at the default context; the long-context sweep follows below.
Raw evidence:
`../benchmarks/qwen35-4b-20261206-154654.{log,json}`.

A later 2040-token repeat diagnostic was stopped during the load-to-inference
transition after three paging samples of 100, 359 and 170 MB/s; reported
headroom stayed above 3.36 GB and no generation had started. The monitor now
allows 12 seconds after server readiness for that transition to settle before
applying the sustained 64 MB/s paging threshold. Its immediate critical
headroom, disk, thermal and process-stall checks remain active. Raw stopped
trace: `../benchmarks/qwen35-4b-20261206-160238.{log,json}`.

`ane.cpp tokenize` now counts chat-formatted tokens without loading model
weights. `scripts/make_context_prompts.py` uses it to build deterministic
key-value retrieval prompts and an expected-answer manifest on the external
SSD. The prepared sequence has 117, 496, 1014, 2040, 4082 and 8117 chat
tokens; the 8117-token prompt leaves space for a 48-token response under the
8192-token KV setting. Input files and expected answers are in
`../benchmarks/context-prompts-20261206-154625/`.

The one-session 8K KV sweep completed all six prompts and exited cleanly in
737.26 seconds, with no safety stop. Prompt rates for 117, 496, 1014, 2040,
4082 and 8117 tokens were 19.18, 27.97, 26.31, 26.69, 24.57 and 21.64
tokens/s. Generation declined from roughly 12 tokens/s on short prompts to
8.89 tokens/s at 8117. Minimum headroom was 3.20 GB, steady headroom 4.32 GB,
steady swap-out rate 0 MB/s, ANE activity 75.81%, GPU activity 21.82% and
CPU 37.6%. The user observed macOS and OpenClaw remaining responsive.
The retrieval check was exact at 117, 496 and 1014 tokens; it missed one or
more requested values at 2040, 4082 and 8117. This is a long-context quality
limit requiring isolation, not a verified accuracy claim for 8K. Raw evidence:
`../benchmarks/qwen35-4b-20261206-154921.{log,json}` and
`../benchmarks/qwen35-4b-20261206-154921-quality.json`.

An in-run `vmmap` snapshot after tensor-range remapping showed 1.2 GB of
mapped-file address space versus 5.0 GB before, while the swapped Foundation
region remained about 3.9 GB. Later in the sweep, large malloc regions grew
as KV entries were touched, but the mapped-file range stayed 1.2 GB. Raw
snapshots: `../benchmarks/vmmap-qwen35-4b-slice-8k-20261206-1550.txt` and
`../benchmarks/vmmap-qwen35-4b-8k-active-20261206-1557.txt`.

The 2040-token retrieval failure was reproducible in two consecutive requests
after a fresh load: both returned exactly the same preceding-line values for
K0059 and K0119. That excludes session reuse as the immediate cause. The same
prompt with `ANE_PREFILL_BATCH=1` returned the identical wrong answer, so the
four-lane prefill path is also not the immediate cause. One-token prefill
processed 2040 tokens at 11.755 tokens/s versus 26.10–26.53 tokens/s with
four lanes. Model capability, INT8 quantization and underlying attention
implementation remain possible causes; a reference comparison is still
needed before assigning blame. The diagnostic runs exited cleanly. After
shutdown, macOS reported 74% reclaimable memory free. Raw evidence:
`../benchmarks/qwen35-4b-20261206-160411.{log,json}`,
`../benchmarks/qwen35-4b-20261206-160411-quality.json`,
`../benchmarks/qwen35-4b-20261206-160749.{log,json}`, and
`../benchmarks/qwen35-4b-20261206-160749-quality.json`.

## Remaining optimization findings

- The loader maps both original shards and compiles/loads ANE kernels one
  layer at a time; it does not expand every BF16 tensor to FP32. It now drops
  the original shard mappings after compilation and retains only the CPU
  embedding/head range. Small DeltaNet CPU weights remain FP32.
- ANE kernel weight payloads and marker files persist on the external SSD.
  `../cache/tmp/` occupies about 8.5 GB. Warm startup still takes roughly
  39–42 seconds because the runtime reconstructs quantized descriptors and
  reloads 96 cached ANE kernels and four output-head chunks. A direct load
  path from persistent quantized bundles is still needed to reduce startup.
- IOSurface inputs/outputs are created once per loaded kernel and reused on
  every evaluation; `vmmap` measured about 77 MB resident in IOSurface regions.
  The remaining prefill path still dispatches first projections per token and
  performs full-attention CPU work for each token. Prefix/KV reuse across
  requests has not been added; sessions reset between requests.
- This fork has INT8 quantization only. Apple's
  [MIL operation reference](https://apple.github.io/coremltools/source/coremltools.converters.mil.mil.ops.defs.html)
  lists both INT4 and INT8 for `constexpr_blockwise_shift_scale`, but states
  decompression may occur at load time or runtime. The current `vmmap` evidence
  does not prove the private ANE runtime keeps weight values compressed during
  execution. An INT4 tiny-kernel compile/eval and memory comparison should
  precede any 4B conversion; no INT4 or Metal fallback was enabled here.
- For the next quality investigation, compare the 2040-token audit prompt
  against a reference Qwen3.5-4B implementation, then isolate INT8 error from
  the Qwen3.5 attention code. Do not describe 2K–8K retrieval as validated
  until that mismatch is resolved.

## Phase 3 checkpoint (paused 2026-12-06 17:04 UTC)

- The Phase 2 commit `6435fec` is protected by annotated tag
  `phase2-ane-baseline` before experimental changes.
- `scripts/compare_qwen35_tokens.py` compares the native chat token IDs with
  the official Hugging Face tokenizer. All six saved audit prompts (117, 496,
  1014, 2040, 4082 and 8117 tokens) matched exactly; raw result:
  `../benchmarks/phase3-tokenizer-comparison.json`. The token-ID CLI and
  comparison script are committed as `9826add`.
- A Python 3.13 CPU-only reference environment lives under `../reference/venv`;
  its managed interpreter and uv cache are also on the external SSD.
  `scripts/reference_qwen35_cpu.py` maps only the original checkpoint's text
  weights into the official Transformers model, omitting the vision tower.
  Model mapping and initial forward pass succeeded. The official PyTorch CPU
  fallback was too slow to finish even a short prompt within the exploratory
  run; both attempts were interrupted cleanly when the user paused work. No
  reference output or numerical comparison is claimed yet.
- A shallow `ggml-org/llama.cpp` checkout is at `../reference/llama.cpp`, commit
  `d270642`. `build-cpu` is configured with `GGML_METAL=OFF`, Apple Accelerate
  BLAS and no server. Build and GGUF conversion have not started. The current
  source has Qwen3.5 support. Resume by building its `llama-completion` target,
  converting the same checkpoint to F16 GGUF on the external SSD, and comparing
  deterministic outputs at the 1024/2048 boundary. Keep production inference
  ANE-only and retain the memory/desktop monitor.

## Phase 3 long-context diagnosis and correction (2026-12-06)

The CPU-only `llama.cpp` reference was built with `GGML_METAL=OFF` and Apple
Accelerate BLAS from upstream commit `d270642`. The original Qwen3.5-4B shards
were converted to BF16 and Q8_0 GGUF under `../reference/`; converter logs are
`../benchmarks/phase3-gguf-{conversion,q8-conversion}.log`. BF16 CPU decoding
was impractically slow on this 16 GB laptop, so the Q8_0 conversion was used
for full retrieval comparisons. It uses the same checkpoint, chat template,
token IDs and greedy decoding, with independent weight quantization. The
`llama-completion --file` option removes one final newline; the prompt
preparation script adds a compensating newline. Verbose logs confirmed exact
token-ID parity at 117, 2040 and 8117 tokens. Q8_0 answered all three audit
prompts exactly. Raw reference logs:
`../benchmarks/phase3-llama-q8-{128,2048,8192}.log`.

Two native numerical errors were found by comparing against the official
Qwen3.5 recurrence and RoPE equations:

1. `ssm_step` read the key from the old DeltaNet state before applying decay.
   The official recurrence decays the state first, then computes the key read
   and correction. Fixed in `dd6680b`; a focused test measured a maximum
   state/output error of `2.98e-8` against the reference equation. After this
   fix, the ANE run answered exactly at 2040 tokens (previously two values
   came from preceding rows). The monitored run achieved 26.346 prompt
   tokens/s, 11.210 generation tokens/s, 7.36 GB minimum reclaimable headroom,
   no swap growth and clean exit. Raw evidence:
   `../benchmarks/qwen35-4b-20261206-212318.{log,json}`.
2. `apply_rope_cached` rotated adjacent dimension pairs. The official Qwen3.5
   text attention uses `rotate_half`, pairing the first and second halves of
   the rotary dimensions. Fixed in `650fd44`; the cached and uncached focused
   tests agreed exactly with the rotate-half equation. Before this fix, a
   six-request resident sweep was exact through 4082 tokens but still missed
   the middle value at 8117 tokens. Raw evidence:
   `../benchmarks/qwen35-4b-20261206-212601.{log,json}` and its
   `-quality.json` report. After the RoPE fix, the resident two-request run
   answered exactly at both 2040 and 8117 tokens. The 8117-token prefill rate
   was 22.19 tokens/s, generation 9.10 tokens/s, minimum reclaimable headroom
   3.84 GB, zero swap growth, steady swap-out 0 MB/s, and clean exit. Raw
   evidence: `../benchmarks/qwen35-4b-20261206-214137.{log,json}` and its
   `-quality.json` report.

The monitored BF16 ANE attempt was stopped before a full answer because
headroom fell below 1.5 GB for three samples, with heavy swap activity during
initialization. It cannot isolate INT8 quantization on this 16 GB machine;
the correctness fixes were independently established in the CPU math paths.
Raw BF16 attempt: `../benchmarks/qwen35-4b-20261206-212021.{log,json}`.
The safety monitor now treats 3 GB as an operating target, while retaining
abort conditions for sustained critical headroom, heavy paging, thermal
warnings and responsiveness stalls. The 2048-token default KV capacity also
caused one early diagnostic to stop during generation at position 2048; later
tests allocate sufficient KV slots explicitly.

The exact 8K result is one deterministic audit case, not a complete claim of
8K reliability. Additional needle positions, content and prompt lengths are
still required, followed by 16K/32K checks where memory permits.

## Phase 3 batched prefill and seeded 8K checks (2026-12-07)

The initial W-lane sweep at 496 chat tokens confirmed exact output at widths
1, 4, 8, 16 and 32, with prefill rates of 11.64, 25.64, 31.14, 34.52 and
37.56 tokens/s. Raw per-run telemetry is linked from
`../benchmarks/phase3-prefill-widths.json`. Source inspection showed that
prefill batched the O projection and FFN but dispatched the first projection
once per token. Commit `5c632f2` now packs the first projection into W lanes
as well. It also corrects the output stride when consuming that projection
in the multi-session decode path.

The post-change 496-token width sweep again passed exact output at all widths.
Prefill rates were 11.67, 38.95, 61.52, 79.40 and 97.63 tokens/s for widths
1, 4, 8, 16 and 32. Raw evidence:
`../benchmarks/phase3-prefill-widths-batched.json` and its linked monitor logs.
A separate width-32 run reached 106.06 tokens/s at 496 tokens and 120.84
tokens/s at 2040 tokens, both exact. The width-32 8K test was stopped by the
safety monitor after three consecutive swap-out samples of 74–141 MB/s, so
width 32 is not the long-context default. Raw stopped run:
`../benchmarks/qwen35-4b-20261206-215855.{log,json}`.

Width 16 answered the 8117-token audit exactly at 58.79 prefill tokens/s and
9.05 generation tokens/s. It had 3.68 GB minimum reclaimable headroom,
0 MB/s steady swap-out and 672 MB total swap growth; raw evidence:
`../benchmarks/qwen35-4b-20261206-220145.{log,json}`. To vary value content,
seed and needle position, `scripts/make_qwen35_context_variants.py` generated
two further prompts of 7992 and 7989 chat tokens. Their needles were at
K0010/K0115/K0365 and K0048/K0244/K0459, respectively. The independent
Q8_0 CPU reference answered both exactly with matching input token IDs;
logs: `../benchmarks/phase3-reference-{early,late}.log`. A resident width-16
ANE session also answered both exactly at 59.27 and 60.27 prefill tokens/s.
That 315-second two-request run exited cleanly with 4.96 GB minimum reclaimable
headroom, no swap growth, no sustained paging, 42.14% steady ANE activity,
3.66% steady GPU activity, 76.75% steady CPU and a 2.35 ms median process
launch probe. Startup was 41.81 seconds; TTFT was 134.85 and 132.55 seconds
for the two 8K prompts. Raw telemetry:
`../benchmarks/qwen35-4b-20261206-220956.{log,json}`; prompt and expected
value manifest: `../benchmarks/phase3-context-variants/`.

The project launcher now defaults to width 16. Width 8 remains a useful
lower-pressure setting, and the environment variable `ANE_PREFILL_BATCH`
can select 1–32. Short-prompt width 32 remains available explicitly.
These results validate three different roughly 8K exact-value prompts under
the current INT8 ANE path. They do not yet establish accuracy for arbitrary
tasks or 16K–32K context.

## Phase 3 resident prefix reuse and chat checkpoints (2026-12-07)

The one-session `serve` scheduler now retains the token IDs and model state
between requests. If the entire processed history is an exact prefix of the
next prompt, it only prefills the suffix. If the tokens differ, it resets the
session. The state includes full-attention KV, DeltaNet recurrent and
convolution buffers, and current logits. A failed prefill/decode invalidates
the cache. A failed batched decode is not retried on potentially modified
states. Responses report `reused_prompt_tokens` and `prefill_tokens`; optional
`return_token_ids` permits exact comparisons.

The 992-to-2040-token completion-style test reused 992 tokens. The incremental
prefill took 10.91 s versus 19.78 s for full reprocessing (1.81x). The exact
generated token IDs and all three requested values matched, and the process
exited cleanly. Its minimum reclaimable headroom was 3.04 GB, with zero steady
swap-out. Raw evidence: `../benchmarks/qwen35-4b-20261207-053317.{log,json}`
and `-prefix-quality.json`; input and expected-value manifest:
`../benchmarks/phase3-prefix-cache/`.

The official Qwen3.5 chat template rewrites a completed assistant turn, so a
subsequent chat prompt does not literally extend the previous generation
prompt. For formatted chat requests with `cache_chat_prefix: true`, the server
now checkpoints immediately before the final assistant header, after verifying
that its token IDs are an exact prefix of the full prompt. The checkpoint
copies only populated attention KV slots plus every DeltaNet recurrent and
convolution state and the logits. On the next request, it restores this state
when the saved token prefix matches; unrelated requests discard it. The
checkpoint is opt-in because it uses additional memory.

An actual two-turn test inserted the first generated answer into the second
turn and compared cached execution with fresh full reprocessing. At 496
first-turn tokens, 489 were reused; cached prefill took 0.65 s versus 4.51 s
(6.97x). At 2040 first-turn tokens, 2033 were reused; cached prefill took
0.88 s for the 62-token suffix versus 19.67 s for the 2095-token fresh prompt
(22.48x). Both second-turn answers were `56` with identical generated token
IDs to their fresh controls. An intervening unrelated request confirmed cache
invalidation. Both monitored runs exited cleanly. The 2K run had 3.52 GB
minimum reclaimable headroom, 3.76 GB steady headroom, zero steady swap-out,
2.6% steady GPU activity and 85.79% steady ANE activity; swap grew 575 MB
overall and then stabilized. Raw evidence:
`../benchmarks/qwen35-4b-20261207-054316.{log,json}` and
`../benchmarks/qwen35-4b-20261207-054502.{log,json}`, each with a
`-chat-cache-quality.json` report. Request templates and manifests are in
`../benchmarks/phase3-chat-cache/`.

The same actual-chat control was then run with the previously CPU-validated
7992-token needle prompt and `ANE_KV_CACHE_TOKENS=8192`. The first turn
retrieved all three exact values. The second turn reused 7985 tokens and
prefilled its 54-token suffix in 2.16 s; the 8039-token fresh control took
139.45 s, a 64.70x prefill reduction. Both returned `56` with identical token
IDs. The 332-second monitored run exited cleanly with 3.36 GB minimum and
5.76 GB steady reclaimable headroom, zero steady swap-out, 39.14% steady ANE
activity, 16.36% steady GPU activity, and 2.49 ms median responsiveness
probe. Swap grew 1.89 GB overall while the monitor remained below its
sustained paging limit. Raw evidence:
`../benchmarks/qwen35-4b-20261207-054818.{log,json}` and its
`-chat-cache-quality.json` report; requests and manifest are in
`../benchmarks/phase3-chat-cache/7992/`.

Checkpoint copying itself costs CPU and memory, but this 8K run kept over
3 GB minimum headroom. The 2K test used `ANE_KV_CACHE_TOKENS=4096` to leave
room for continuation.
At the Phase 3 commit the model still had an 8192-token hard maximum, so
16K–32K context needed separate position, KV-capacity and memory validation.
The cache had been
validated for exact prefixes and two-turn chats, not arbitrary edits to a
long conversation or concurrent sessions.

### API serving preparation

The current `serve` mode is a loopback newline-delimited JSON socket. It
keeps one model resident and reports token counts and timing, but it is not
HTTP, cannot stream individual tokens to clients, and does not implement
request cancellation or structured tool-call responses. An OpenAI-compatible
adapter should use this resident scheduler and add `/v1/models` and
`/v1/chat/completions`, map chat messages through the checkpoint-aware Qwen
template, enforce the 8192-token model limit before queueing, and report
`prompt_tokens`, `completion_tokens` and `total_tokens`. Streaming should
emit deltas during decoding and a final usage chunk; cancellation should
remove queued work or stop active decoding and invalidate its partial state.
Tool calls require a tested message serializer and structured response parser.
OpenClaw configuration remains unchanged pending API and correctness tests.

## Phase 4 native HTTP and extended context (2026-12-07)

The Phase 3 state is preserved by Git tag `phase3-ane-prefix-cache` at
`phase3-ane-prefix-cache`; `phase2-ane-baseline` remains in place. The Qwen KV capacity can
now be configured through `ANE_KV_CACHE_TOKENS` up to 32768. Capacity is not
a claim of correctness at that length: only the Phase 3 8K probes have been
validated with multiple ANE and CPU-reference prompts.

The new `http` mode keeps one resident model and one inference session on
loopback. It supports `GET /health`, `GET /v1/models`, and
`POST /v1/chat/completions` with ordinary JSON or SSE streaming. The request
parser applies the checkpoint's Qwen chat template to messages and tools.
Responses include OpenAI-style usage, stop and length finish reasons, parsed
structured tool calls, and `ane_cache` prefix statistics. The server rejects
requests whose prompt plus requested completion exceed the configured KV
capacity. Disconnected clients cancel prefill or decode and invalidate their
partial state. A FIFO queue serializes requests, and `/shutdown` drains work
and exits cleanly. `/health` reports queue depth, cache hits/misses,
cancellations and cache evictions. Exact token-prefix matching controls
reuse; changed system prompts, tool definitions, edited messages, shortened
histories and unrelated conversations invalidate state. A saved chat boundary
checkpoint covers full attention KV and DeltaNet recurrent/convolution state.
Whole-session cache eviction occurs when reclaimable headroom is below 3.5 GB
at a response boundary. The HTTP mode defaults to an 8192-token KV capacity;
set `ANE_MODE=http` with the external-SSD launcher.

The monitored 4096-capacity integration run passed all 25 behavior checks:
plain and streamed output, SSE usage, stop sequences, prefix reuse and branch
handling, structured tool calls and tool-result follow-up, a 16-tool prompt
with memory injection, context rejection, cancellation during prefill,
single-session queuing and graceful shutdown. Cold startup was 42.97 s; the
121.39 s run exited with code 0. A two-turn chat reused 489 of 544 prompt
tokens and responded in 0.71 s. Minimum reclaimable headroom was 3.36 GB,
median steady headroom 3.84 GB, median steady ANE activity 93.71%, median
steady GPU activity 4.11%, median responsiveness probe 2.07 ms, and median
steady swap-out 0 MB/s. The largest sampled swap-out rate was a brief
139.99 MB/s; swap grew 636 MB overall. Raw evidence:
`../benchmarks/phase4-http-integration-20261207-065001.{json,log}`.
The first run passed the behavior checks but its harness sent `/shutdown`
twice and then terminated the process; the corrected harness rerun above
confirmed clean server exit. That first report is retained at
`../benchmarks/phase4-http-integration-20261207-064656.{json,log}`.

The native 12K sweep used two seeded exact-value prompts with needles at
different positions. Both retrieved all three values; prefill was 44.37 and
42.91 tokens/s, generation 7.67 and 7.89 tokens/s. The 596.7 s monitored
run exited cleanly with 3.20 GB minimum headroom and zero steady swap-out:
`../benchmarks/qwen35-4b-20261207-055955.json` and its
`-phase4-quality.json` report. Two passing probes do not establish general
12K reliability.

The 16K sweep was mixed. A 15898-token prompt with seed 301 requested
K0019/K0456/K0826; the first two values were exact, but the third came from
the immediately adjacent K0827 row. A second 15892-token prompt with seed
302 retrieved all three values. The monitored 1024.64 s run exited cleanly,
with 2.40 GB minimum headroom (one sample), 4.48 GB steady headroom and zero
steady swap-out. Prefill was 35.35/30.33 tokens/s and generation
7.36/6.73 tokens/s. Raw evidence:
`../benchmarks/qwen35-4b-20261207-061641.json` and its
`-phase4-quality.json` report. The CPU-only llama.cpp Q8_0 reference,
using the exact same rendered template and 15898 prompt tokens, returned
the same adjacent-row error at 55.61 tokens/s prefill:
`../benchmarks/phase4-reference-16000-early-exact-template.log`. This
isolates this failure from an ANE-only KV or batching fault, but does not
prove all 16K behavior is correct. The 16K length is **not validated**;
24K/32K retrieval testing is deferred pending stronger long-context probes.
The generated prompts and manifest are in
`../benchmarks/phase4-context-prompts/`.

An optional OpenClaw provider and separate agent are prepared in
`openclaw/aneon-local.patch.json5`. An isolated external-SSD OpenClaw config
accepted the patch; the active OpenClaw config and default agents remain
unchanged. OpenClaw 2026.12.3 runs under Homebrew `node@24`; the default
Homebrew Node 25 executable is currently missing `libsimdjson.33.dylib`.
OpenClaw's unrestricted agent fixed prompt and tools were estimated at 10765
tokens before chat history and failed its 8192-token precheck. The optional
agent therefore disables skills and allows only `read`, `exec`,
`memory_search` and `memory_get` under the per-agent `coding` tool profile.
The prepared provider advertises 6144 tokens, matching the monitored
two-turn result below. This leaves limited room for large histories and is
an experimental agent configuration, not a replacement for the default.

An isolated real OpenClaw agent made a single 8192-capacity `PING` turn with
4052 input tokens in 53.85 s. The monitored 114.06 s run exited cleanly,
with 3.52 GB minimum headroom, no swap growth and 94.86% peak ANE activity:
`../benchmarks/phase4-openclaw-agent-20261207-070118.{json,log}`.
A separate single-turn agent used the model's structured `read` tool to read
an external-SSD file containing `CODE=ANE0427`; OpenClaw's transcript
records the assistant tool call, tool result and final `ANE0427` answer.
That 8192-capacity monitored run exited cleanly with 3.68 GB minimum
headroom, 1.71 GB swap growth, median steady swap-out zero and a 1.99 ms
median responsiveness probe. Evidence:
`../benchmarks/phase4-openclaw-agent-20261207-071243.{json,log}` and
`../benchmarks/phase4-openclaw-agent-20261207-071243-tool-trace.json`.

Two-turn OpenClaw runs with the original three-sample paging trigger stopped
during the second turn. A revised monitor requires eight consecutive samples
over 64 MB/s (approximately 15 seconds) while retaining the 1.5 GB critical
headroom and 1-second desktop-probe stops. At 6144 capacity, a `PING` turn
followed by a real `read` tool turn completed in 198.31 s, exited cleanly,
held at least 3.68 GB reclaimable headroom and grew swap by 1.87 GB.
Median steady swap-out was zero, median GPU activity 4.07%, and median
responsiveness probe 1.96 ms. OpenClaw compacted the session before the
second turn, so this proves functional multi-turn serving and tool execution,
not cross-turn prefix-cache reuse. Evidence:
`../benchmarks/phase4-openclaw-agent-20261207-071617.{json,log}`.
The compaction, tool call and tool result are retained in its
`-tool-trace.json` report.
The same two-turn task at 8192 capacity also completed under the revised
monitor, but minimum headroom fell to 1.76 GB and swap grew 3.87 GB;
median GPU activity was 12.84%, with 53.10% peak. OpenClaw again compacted
before the second turn. The server reported one cache hit across three model
requests, attributable to within-turn reuse after the tool result rather
than preserved cross-turn history. Evidence:
`../benchmarks/phase4-openclaw-agent-20261207-072025.{json,log}`.
Its `-tool-trace.json` report also records compaction before the second turn.
Neither run supports claiming sustained 8K OpenClaw agent operation with the
approximately 3 GB headroom target. A broader tool set, longer histories
and larger memory injections remain unverified through OpenClaw itself,
although the HTTP integration test exercised a 16-tool memory-injected
request. Test harnesses remove `localService` from temporary configs so
OpenClaw cannot restart an unmonitored second model process after a safety
stop. The active OpenClaw configuration remains untouched.

## Public release preparation and live OpenClaw deployment

The `aneon-engine` public fork retains the original `skyfallsin/ane.cpp`
ancestry at `b87bf57356c26025853a60cddfe4b58784ee4fda`. The 54
unpublished local commits were rewritten to remove external-volume paths and
use the GitHub no-reply identity for local authorship. Upstream authorship is
unchanged. The Phase 2, 3 and 4 milestone tags were retained against the
rewritten local commits. The release-branch/tag audit covered all reachable
blobs: no credential markers, local machine paths or private IP addresses
were found, and no blob exceeded 2 MB. Model weights and local benchmark logs
remain outside the repository. A private pre-rewrite Git bundle is retained
on the external volume.

A clean arm64 checkout configured and built with pinned dependency sources;
its HTTP protocol test and `aneon --help` passed. The binary has no Metal
framework linkage. The optional LaunchAgent renderer passed `plutil -lint`,
and a loaded-model SIGTERM test exited cleanly.

The installed OpenClaw 2026.12.3 configuration was backed up privately before
adding `aneon-local`. A structural comparison showed only the optional agent,
provider and `models.mode` added; the original default agent and providers
were unchanged. The active Gateway requires agent requests without `--local`;
that flag is reserved for offline state ownership. OpenClaw initially seeded
the new agent workspace with 19 KB of default bootstrap files, causing a 6K
fixed-prompt overflow. The dedicated workspace now uses 689 bytes of concise
instructions. The original files are backed up privately.

A fresh live Gateway turn made a real `read` tool call and returned the fixture
value. The monitored 125.31-second run had 3.52 GB minimum reclaimable
headroom, 2.29 GB swap growth, zero median steady swap-out, 94.7% peak ANE
activity and a 2.12 ms median desktop probe. It exited cleanly. Raw evidence:
`../benchmarks/aneon-live-openclaw-20261207-082452.json` and the agent
transcript in the private OpenClaw state.

A live two-turn Gateway run answered `PING` first, but OpenClaw compacted
before the second turn and the client timed out after 200 seconds. Its
compaction summary was truncated to fit the 6K budget. The server exited
cleanly without a monitor stop; the run reached 2.40 GB minimum headroom and
3.61 GB swap growth. Evidence:
`../benchmarks/aneon-live-openclaw-20261207-081730.json`. The 6K isolated
two-turn success does not generalize to this active Gateway configuration.

The restored `localService` uses a mounted-volume guard and 15-minute idle
shutdown. From a stopped state, OpenClaw launched ANEon on demand, answered
`PING` and accepted a graceful `/shutdown`. The monitored run completed in
108.32 seconds, peaked at 92.13% ANE activity, and had zero median steady
swap-out with a 3.88 ms median desktop probe. Its 2.08 GB minimum headroom
occurred around model readiness; minimum headroom from 70–110 seconds was
3.36 GB.
Swap grew 5.39 GB with short paging bursts but no sustained heavy paging.
Evidence: `../benchmarks/aneon-live-autostart-20261207-164631.json`.

A second installed-Gateway test used a simple `PING` then `PONG` conversation
with one resident session. Both turns returned the expected text. The second
turn took 143.61 seconds, with 2.24 GB minimum headroom, 3.38 GB swap
growth, zero median steady swap-out, 94.58% peak ANE activity, a 2.21 ms
median desktop probe and clean server exit. The server reported three cache
hits and four misses by the end. Raw evidence:
`../benchmarks/aneon-live-multiturn-20261207-165236.json`. This establishes
basic live conversation continuity but shows costly compaction and lower
memory headroom than a fresh tool turn.

The `PING` then `read` Gateway follow-up was repeated with a 300-second
per-turn deadline. `PING` passed, but the tool follow-up again returned
`timeout` after repeated ANE cache accesses. The 424.52-second monitored run
had 2.72 GB minimum headroom, 4.03 GB swap growth, zero median steady
swap-out, 96.62% peak ANE activity, a 2.29 ms median desktop probe and clean
server exit. No second-turn answer was recorded. Evidence:
`../benchmarks/aneon-live-openclaw-20261207-165829.json`. The live service
remains useful for fresh tool turns and basic conversations, while multi-turn
tool workflows remain an open compatibility issue.
