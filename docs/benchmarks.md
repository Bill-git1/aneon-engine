# Benchmarks and evidence

All release measurements below used a MacBook Air M4 with 16 GB unified memory and macOS 27.2.1. The checkpoint was the original Qwen3.5-4B safetensors model. The tested ANE path used per-row INT8 compiled weight constants, width-16 prefill and no Metal inference linkage. Different rows describe different workloads and should not be combined into a single utilisation claim.

| Workload | Observed result |
| --- | --- |
| Eleven consecutive 1,024-token resident responses over 980 seconds | 11.56–11.93 generated tokens/s; 99.87% steady ANE utilisation; minimum 3.04 GB reclaimable headroom; zero steady swap-out; clean shutdown |
| 8K cached chat comparison | 7,985 reused prompt tokens; cached suffix prefill 2.16 s versus 139.45 s fresh; identical generated token IDs; minimum 3.36 GB headroom |
| 4K HTTP integration, 26 checks | All checks passed; cold model startup 42.97 s; 4.11% median steady GPU activity; minimum 3.36 GB headroom; median steady swap-out zero; clean exit |
| 6K OpenClaw agent, two turns with read tool | Correct tool execution; 3.68 GB minimum headroom; 1.87 GB swap growth; median steady swap-out zero; median GPU activity 4.07%; clean exit |
| Installed OpenClaw Gateway, fresh 6K read-tool turn | Real `read` call and correct fixture value; 3.52 GB minimum headroom; 2.29 GB swap growth; 94.7% peak ANE activity; zero median steady swap-out; clean exit |
| Installed Gateway, simple 6K two-turn conversation | Correct `PING` and `PONG`; second turn 143.61 s; 2.24 GB minimum headroom; 3.38 GB swap growth; zero median steady swap-out; clean exit |
| Installed OpenClaw Gateway, managed cold start and 6K `PING` | On-demand startup and correct answer in 108.32 s; 2.08 GB transient minimum headroom, 3.36 GB minimum from 70–110 s; 5.39 GB swap growth; zero median steady swap-out; graceful shutdown |

A separate loaded-service SIGTERM check exited with code 0 after 46.41 seconds including model load, with 4.64 GB minimum headroom. This checks an idle managed stop, not cancellation of an active prompt.

The 8K OpenClaw two-turn run also answered correctly, but headroom fell to 1.76 GB and swap grew 3.87 GB. Its conversation was compacted before the second turn. It is not the recommended 16 GB deployment setting.

The installed Gateway answered a first 6K turn, then compacted before a
second turn and exceeded the 200-second client deadline. That monitored run
reached 2.40 GB minimum headroom and 3.61 GB swap growth. This is a failed
multi-turn deployment check, separate from the successful isolated two-turn
test, successful simple live two-turn conversation and successful fresh live
tool call.

A repeat of the live Gateway file-tool follow-up with a 300-second turn
deadline also timed out. The first `PING` turn was correct; the second returned
timeout after repeated model requests. The 424.52-second monitored run reached
2.72 GB minimum headroom and 4.03 GB swap growth, with zero median steady
swap-out and clean server exit. More client time did not make this tested
multi-turn tool workflow usable.

Exact-value retrieval passed three roughly 8K prompts with CPU-reference checks and two 12K prompts in a limited sweep. At 16K, one of two prompts returned an adjacent row's value. The same exact-template CPU-only Q8_0 reference made that error. This does not establish reliable 16K retrieval; 24K and 32K were not run. Prefill for the two 12K prompts was 44.37 and 42.91 tokens/s. These correctness probes were not the sustained-generation benchmark.

## Reproduction

The repository includes monitored benchmark and API harnesses under scripts/. They expect the Qwen checkpoint and benchmark workspace in the project directory layout used by the launcher. Start with the protocol test and a short deterministic prompt. Monitor reclaimable headroom, page-out and swap-out rates, ANE/GPU activity, power, thermal state and desktop responsiveness during longer runs. The harnesses stop on sustained critical memory pressure or continuous heavy paging; stable swap growth alone is not an abort condition.

The detailed development log is [IMPLEMENTATION.md](../IMPLEMENTATION.md). Local raw telemetry contains machine-specific paths and OpenClaw session material, so it is retained outside the public source tree. The release's aggregate measurements are recorded in a sanitized JSON summary under benchmarks/. Reproduction on another Mac should report hardware, OS, checkpoint, context allocation, prefill width, sampling settings, prompt length, startup time, throughput, memory and paging together.
