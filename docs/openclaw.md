# OpenClaw integration

The tested OpenClaw version is 2026.12.3. ANEon Engine appears as a separate local provider and agent; it does not replace the default agent, Apple Foundation Models utility model, Ornith or remote providers. The public [configuration template](../openclaw/aneon-local.patch.json5) contains placeholders and no personal credentials.

## Prepare a local patch

Build ANEon Engine and download Qwen3.5-4B first. Keep a private backup of the existing OpenClaw configuration outside the public checkout. Replace every /path/to placeholder in a copy of the template with paths on your external volume. Keep the provider at a 6,144-token context and maxTokens 512 initially.

~~~sh
export ANEON_ROOT=/Volumes/EXTERNAL/AI
cp "$HOME/.openclaw/openclaw.json" "$ANEON_ROOT/cache/openclaw-before-aneon.json"
chmod 600 "$ANEON_ROOT/cache/openclaw-before-aneon.json"
cp "$ANEON_ROOT/aneon-engine/openclaw/aneon-local.patch.json5" "$ANEON_ROOT/cache/aneon-local.patch.json5"
mkdir -p "$ANEON_ROOT/cache/aneon-workspace"
cp "$ANEON_ROOT/aneon-engine/openclaw/workspace/"*.md "$ANEON_ROOT/cache/aneon-workspace/"
~~~

Edit the private copy and replace the example engine, model, cache, workspace
and external-volume paths. Validate before applying:

The five short workspace files keep OpenClaw's fixed prompt within the tested
6,144-token profile. A new empty workspace can be populated with much longer
default bootstrap files. Inspect `/context detail` if OpenClaw reports context
overflow before the first turn; shorten only this optional agent's workspace
instructions or tool profile. Do not alter another agent's workspace.

~~~sh
openclaw --version
openclaw config patch --file "$ANEON_ROOT/cache/aneon-local.patch.json5" --dry-run
openclaw config patch --file "$ANEON_ROOT/cache/aneon-local.patch.json5"
openclaw config validate
openclaw agents list
~~~

OpenClaw merges this provider and agent into the existing configuration. The ANEon agent uses a per-agent coding profile limited to read, exec, memory_search and memory_get, with skills disabled. An unrestricted OpenClaw fixed prompt plus tools exceeded 8K before conversation history in the M4 test. Do not widen the tool list without measuring the resulting prompt and memory use.

The localService block can start the ANEon process when selected. It uses a
120-second readiness deadline, a 600-second provider timeout and a 15-minute
idle shutdown for an OpenClaw-started process. If you run the server yourself
first, OpenClaw can reuse the healthy localhost service. An optional
[LaunchAgent](service.md) can own the service instead; remove localService from
the private provider config when using it to avoid a startup race. Model files
and caches stay on the configured external volume.

## Use the optional agent

For a Gateway CLI turn without channel delivery:

~~~sh
openclaw agent --agent aneon-local --message "Reply with PING."
~~~

The installed Gateway owns active agent state. `--local` is for exclusive
offline operation and is refused while that Gateway is running.

Choose ANEon Engine from the OpenClaw agent picker for interactive use. Choose your existing main, Ornith or remote agent to switch back. Existing agent identifiers vary by installation; check openclaw agents list. For the tested installation they are main and local, with ANEon added as aneon-local.

The ANEon service can also be started explicitly:

~~~sh
ANEON_MODEL_DIR="$ANEON_ROOT/models/Qwen3.5-4B" ANEON_DATA_DIR="$ANEON_ROOT/cache" \
  "$ANEON_ROOT/aneon-engine/scripts/run_aneon.sh"
~~~

Check the service with `curl --fail http://127.0.0.1:8088/health`. To stop a
manually launched service after its active request finishes, send the required
empty POST body:

~~~sh
curl --fail -X POST -d '' http://127.0.0.1:8088/shutdown
~~~

An OpenClaw-started service also stops after the configured 15-minute idle
period. The next ANEon request starts it again. See the [API guide](api.md).

## Memory and compaction

The 6K isolated test completed two agent turns and a real file-reading tool call with at least 3.68 GB reclaimable headroom. OpenClaw compacted the conversation before the second turn because its fixed prompt and tools consumed about 4K tokens. Cross-turn ANE prefix reuse was therefore not demonstrated in that test. An 8K two-turn run completed but dropped to 1.76 GB minimum headroom and grew swap by 3.87 GB. Keep the conservative 6K profile on a 16 GB machine.

The installed Gateway was also tested with the short dedicated workspace. A
fresh 6K agent turn called the real `read` tool, returned the fixture value and
shut down cleanly. The monitored run had 3.52 GB minimum headroom, zero median
steady swap-out and 2.12 ms median desktop probe time. A two-turn Gateway run
answered its first turn but compacted before the second and exceeded a
200-second client deadline; its compaction summary was truncated by the small
foreground budget. A separate simple two-turn Gateway conversation did finish
correctly, but its second `PONG` turn took 143.61 seconds and minimum headroom
was 2.24 GB. A repeat of the file-tool follow-up with a 300-second turn
deadline also timed out after a correct first turn. For tool tasks, start a
fresh ANEon conversation until this compaction path is improved. The isolated
two-turn result should not be taken as proof that every installed Gateway
configuration can complete the same history.

OpenClaw's `localService` also started ANEon from a stopped state and answered a
fresh `PING` turn. The monitored 108.32-second run had a transient 2.08 GB
minimum headroom around model readiness; from 70–110 seconds its minimum was
3.36 GB.
Swap grew by 5.39 GB, with zero median steady swap-out and 3.88 ms median
desktop probe time. The service responded to graceful shutdown. These startup
figures are separate from the fresh read-tool result above.

OpenClaw's compaction is a safety mechanism. Do not disable it globally to chase cache hits. Reduce per-agent tool and skill overhead, or use a machine with more memory, before testing longer histories. The HTTP API itself passed exact-prefix and branch-invalidation checks.

## Restore

Stop the ANEon service, then restore the private backup only if you want to remove the optional provider and agent. This replaces any other config edits made since the backup, so inspect differences first.

~~~sh
cp "$ANEON_ROOT/cache/openclaw-before-aneon.json" "$HOME/.openclaw/openclaw.json"
openclaw config validate
~~~

No OpenClaw authentication files or personal config should be committed to this repository.
