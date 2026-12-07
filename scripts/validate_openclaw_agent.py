#!/usr/bin/env python3
"""Run isolated OpenClaw turns against a monitored resident ANE server."""

import argparse
import http.client
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import benchmark_qwen35_4b as monitor


PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT / "ane.cpp"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--tool-only", action="store_true")
    args = parser.parse_args()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report_path = PROJECT / f"benchmarks/phase4-openclaw-agent-{stamp}.json"
    log_path = PROJECT / f"benchmarks/phase4-openclaw-agent-{stamp}.log"
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    config = json.loads((PROJECT / "cache/tmp/phase4-openclaw-config.json").read_text())
    provider = config["models"]["providers"]["ane-local"]
    provider["baseUrl"] = f"http://127.0.0.1:{port}/v1"
    provider.pop("localService", None)  # never launch an unmonitored second server
    provider["models"][0]["contextWindow"] = args.context
    agent_config = config["agents"]["entries"]["ane-local"]
    agent_config["skills"] = []
    agent_config["tools"] = {"profile": "coding", "allow":
                             ["read", "exec", "memory_search", "memory_get"]}
    config_path = PROJECT / f"cache/tmp/phase4-openclaw-monitored-{stamp}.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    server_env = os.environ.copy()
    server_env.update({"ANE_MODE": "http", "ANE_PORT": str(port),
                       "ANE_KV_CACHE_TOKENS": str(args.context)})
    started = time.monotonic()
    baseline_swap = monitor.swap_mb()
    server = subprocess.Popen([str(REPO / "scripts/run_qwen35_4b.sh")],
                              cwd=REPO, env=server_env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1)
    ready = threading.Event()
    stop_watch = threading.Event()
    samples = []
    result = {"port": port, "context_capacity": args.context,
              "config_path": str(config_path),
              "stop_reason": None, "agent_turns": [],
              "monitor_policy": {"critical_headroom_gb": 1.5,
                                 "heavy_paging_mb_s": 64,
                                 "heavy_paging_consecutive_samples": 8,
                                 "responsiveness_probe_ms": 1000}}

    def read_server():
        with log_path.open("w") as log:
            for line in server.stdout:
                log.write(line)
                log.flush()
                if "http listening on" in line:
                    result["startup_ms"] = round((time.monotonic() - started) * 1000, 1)
                    ready.set()

    def watch():
        critical = paging = stalled = 0
        previous = None
        while server.poll() is None and not stop_watch.is_set():
            elapsed = time.monotonic() - started
            _, headroom = monitor.memory_headroom()
            sample = {"elapsed_s": round(elapsed, 2), "headroom_gb": headroom,
                      "swap_used_mb": monitor.swap_mb(),
                      "responsiveness_probe_ms": monitor.responsiveness_probe_ms()}
            sample.update(monitor.vm_stats())
            sample.update(monitor.ane_sample())
            sample.update(monitor.process_stats(server.pid))
            if previous:
                dt = max(0.001, sample["elapsed_s"] - previous["elapsed_s"])
                for key in ("pageouts", "swapouts"):
                    if sample.get(key) is not None and previous.get(key) is not None:
                        sample[key + "_mb_s"] = round(max(0, sample[key] - previous[key]) *
                            sample["page_size"] / 1048576 / dt, 2)
            samples.append(sample)
            previous = sample
            critical = critical + 1 if headroom is not None and headroom < 1.5 else 0
            after_grace = elapsed > max(75, result.get("startup_ms", 0) / 1000 + 12)
            paging_rate = max(sample.get("pageouts_mb_s", 0), sample.get("swapouts_mb_s", 0))
            paging = paging + 1 if after_grace and paging_rate > 64 else 0
            stalled = stalled + 1 if sample["responsiveness_probe_ms"] > 1000 else 0
            if critical >= 3 or paging >= 8 or stalled >= 3:
                result["stop_reason"] = ("critical headroom" if critical >= 3 else
                    "heavy paging" if paging >= 3 else "desktop probe stalled")
                server.terminate()
                return
            time.sleep(0.5)

    reader = threading.Thread(target=read_server, daemon=True)
    watcher = threading.Thread(target=watch, daemon=True)
    reader.start()
    watcher.start()
    try:
        if not ready.wait(timeout=120):
            raise RuntimeError("ANE HTTP server did not become ready")
        time.sleep(10)
        agent_env = os.environ.copy()
        agent_env["OPENCLAW_CONFIG_PATH"] = str(config_path)
        agent_env["OPENCLAW_STATE_DIR"] = str(PROJECT / "cache/tmp/phase4-openclaw-state")
        session_key = f"agent:ane-local:monitored-{stamp}"
        fixture = PROJECT / "openclaw-workspace/phase4-tool-fixture.txt"
        fixture.parent.mkdir(parents=True, exist_ok=True)
        fixture.write_text("CODE=ANE0427\n")
        turns_to_run = [
            ("plain", "Reply with only the word PING."),
            ("read_tool", f"Use the read tool to open {fixture}. Reply with only its CODE value.")
        ]
        if args.tool_only:
            turns_to_run = turns_to_run[1:]
        for name, message in turns_to_run:
            agent = subprocess.run([
                "/opt/homebrew/opt/node@24/bin/node",
                "/opt/homebrew/lib/node_modules/openclaw/openclaw.mjs",
                "agent", "--local", "--agent", "ane-local", "--json", "--timeout", "180",
                "--session-key", session_key, "--message", message],
                cwd=REPO, env=agent_env, capture_output=True, text=True, timeout=200)
            result["agent_turns"].append({"name": name, "exit_code": agent.returncode,
                                          "stdout": agent.stdout, "stderr": agent.stderr})
            if server.poll() is None:
                try:
                    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    connection.request("GET", "/health")
                    result["agent_turns"][-1]["health"] = json.loads(
                        connection.getresponse().read())
                    connection.close()
                except Exception as error:
                    result["agent_turns"][-1]["health_error"] = repr(error)
            if agent.returncode != 0 or result["stop_reason"]:
                break
    except Exception as error:
        result["client_error"] = repr(error)
    finally:
        if server.poll() is None:
            try:
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                connection.request("POST", "/shutdown", body="")
                result["shutdown"] = json.loads(connection.getresponse().read())
                connection.close()
            except Exception as error:
                result["shutdown_error"] = repr(error)
                server.terminate()
        try:
            result["server_returncode"] = server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            result["server_returncode"] = server.wait()
            result["stop_reason"] = result["stop_reason"] or "shutdown timeout"
        stop_watch.set()
        reader.join(timeout=2)
        watcher.join(timeout=2)
        result["total_s"] = round(time.monotonic() - started, 2)
        result["headroom_min_gb"] = min((s["headroom_gb"] for s in samples
                                         if s["headroom_gb"] is not None), default=None)
        result["swap_delta_mb"] = (max((s["swap_used_mb"] - baseline_swap for s in samples
                                        if s["swap_used_mb"] is not None), default=None)
                                   if baseline_swap is not None else None)
        result["ane_peak_pct"] = max((s.get("ane_utilization_pct", 0)
                                      for s in samples), default=0)
        result["samples"] = samples
        turns = result["agent_turns"]
        content_passed = (len(turns) == 1 and "ANE0427" in turns[0]["stdout"]
                          if args.tool_only else len(turns) == 2 and
                          "PING" in turns[0]["stdout"] and "ANE0427" in turns[1]["stdout"])
        result["passed"] = (result["stop_reason"] is None and
            result.get("client_error") is None and result["server_returncode"] == 0 and
            all(turn["exit_code"] == 0 for turn in turns) and content_passed)
        report_path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items()
                          if k not in ("samples", "agent_turns")}, indent=2))
        for turn in turns:
            print(turn["name"], turn["exit_code"], turn["stdout"][:300])
        print("Report:", report_path)
        raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
