# Troubleshooting

## ANE program or model load fails

Confirm the terminal is arm64, the model directory has both safetensors shards plus config and tokenizer files, and the external volume is mounted. Check that the compiled binary is from a clean Release build. Private Apple Neural Engine APIs can change with macOS updates; record the OS and SDK version when reporting a failure. The runtime does not fall back to Metal.

## The external SSD is disconnected

Stop requests and remount the volume. The launcher checks for the model and executable before starting and will exit if either is missing. Do not create a substitute directory at the same /Volumes mount path on the internal disk. A managed service should have controlled restart behavior and should not repeatedly retry while the drive is absent.

## Startup is slow

A cold model load on the tested M4 took about 40–44 seconds. ANE compilation can be slower when compiled artifacts are absent or invalidated. Keep ANE_CACHE_DIR on the external SSD. Persistent HTTP service avoids paying this cost for every request.

## The desktop becomes sluggish or swap grows

Reduce simultaneous model processes, use one session, shorten the prompt and begin with a 6,144-token KV allocation. Monitor memory_pressure -Q, vm_stat, swapusage and ANE/GPU samples together. Brief swap growth can settle; continuous heavy paging or sustained critical headroom requires stopping the workload. The 8K OpenClaw two-turn run completed but missed the roughly 3 GB headroom target.

## HTTP errors

Use GET /health to confirm readiness. A 422 chat response means prompt tokens plus max_tokens exceed the configured context capacity. A model mismatch or unsupported role/content shape returns a client error. The server accepts text only and one completion at a time. The default port is 8088 on 127.0.0.1; use ANEON_PORT to change it. A queued request can wait behind a long prefill.

## OpenClaw context overflow

A full OpenClaw tool catalog exceeded an 8K context window before history. Use the separate 6K agent and its narrow per-agent tool profile. OpenClaw may compact between turns; the tested 6K run did. Keep the existing utility model and other agents available. Avoid changing global compaction rules merely to improve cache hits.

## OpenClaw CLI fails before inference

Inspect openclaw --version and openclaw config validate. In the tested installation, the Homebrew default Node executable was missing libsimdjson.33.dylib, while the installed node@24 executable ran OpenClaw 2026.12.3. Fix the local Node installation rather than editing ANEon model code for that failure.

## Report an issue

Include a minimized prompt, exact command, sanitized log, model checkpoint identifier, hardware/OS, context and prefill settings, memory pressure and paging observations. Remove API keys, local user paths, OpenClaw session data and unrelated private content before posting.
