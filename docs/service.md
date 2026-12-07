# Optional managed service on macOS

The default OpenClaw template uses localService to start ANEon Engine on demand. A LaunchAgent is available for users who want the model ready after login. Choose one lifecycle owner. When using the LaunchAgent, remove localService from the private OpenClaw provider entry so OpenClaw does not race it during startup.

The renderer creates a user LaunchAgent with RunAtLoad, a 120-second restart throttle and a KeepAlive PathState tied to the external volume. The launcher checks that the volume is a separate mounted filesystem and that model files and executable exist before creating caches. It binds only 127.0.0.1. Logs are private files under the external cache; logs older than 14 days are pruned on startup.

~~~sh
export ANEON_ROOT=/Volumes/EXTERNAL/AI
cd "$ANEON_ROOT/aneon-engine"
python3 scripts/render_launch_agent.py \
  --repo "$ANEON_ROOT/aneon-engine" \
  --model "$ANEON_ROOT/models/Qwen3.5-4B" \
  --cache "$ANEON_ROOT/cache" \
  --volume /Volumes/EXTERNAL \
  --output "$ANEON_ROOT/cache/io.github.billgit1.aneon-engine.plist"
plutil -lint "$ANEON_ROOT/cache/io.github.billgit1.aneon-engine.plist"
~~~

Install only after checking the rendered paths and confirming no other ANEon service is listening on port 8088:

~~~sh
mkdir -p "$HOME/Library/LaunchAgents"
cp "$ANEON_ROOT/cache/io.github.billgit1.aneon-engine.plist" "$HOME/Library/LaunchAgents/io.github.billgit1.aneon-engine.plist"
chmod 600 "$HOME/Library/LaunchAgents/io.github.billgit1.aneon-engine.plist"
launchctl bootstrap gui/$(id -u) "$HOME/Library/LaunchAgents/io.github.billgit1.aneon-engine.plist"
~~~

Check the job and HTTP readiness:

~~~sh
launchctl print gui/$(id -u)/io.github.billgit1.aneon-engine
curl --fail http://127.0.0.1:8088/health
ls "$ANEON_ROOT/cache/logs"
~~~

A cold model load can take about 40–44 seconds on the tested M4. The /health endpoint reports queue, cache, cancellation and context information once ready. If the external volume is absent, the launcher exits before writing caches; the KeepAlive condition prevents repeated restarts while the mount is missing. Filesystem watch events can be imperfect, so check the job after remounting.

Stop and unload the managed service with launchctl, not POST /shutdown while KeepAlive is active:

~~~sh
launchctl bootout gui/$(id -u)/io.github.billgit1.aneon-engine
~~~

ANEon Engine handles SIGTERM/SIGINT by closing the listener, finishing accepted work and releasing the model. Restart after an update:

~~~sh
launchctl kickstart -k gui/$(id -u)/io.github.billgit1.aneon-engine
~~~

The single-session queue and cache eviction heuristic provide memory-aware operation, but launchd does not independently measure headroom. Monitor memory_pressure -Q, vm_stat and the /health counters during sustained workloads. Stable swap can be acceptable; continuous heavy paging or desktop stalls call for stopping the workload. Avoid loading a second local model at the same time on a 16 GB Mac.
