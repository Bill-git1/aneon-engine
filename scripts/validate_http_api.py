#!/usr/bin/env python3
"""Exercise the resident ANE HTTP API under the existing memory safety policy."""

import concurrent.futures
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
MODEL_ID = "qwen3.5-4b-ane"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--openclaw", action="store_true",
                        help="also run an isolated OpenClaw agent against this server")
    parser.add_argument("--context", type=int, default=4096)
    args = parser.parse_args()
    output = PROJECT / "benchmarks"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report_path = output / f"phase4-http-integration-{stamp}.json"
    log_path = output / f"phase4-http-integration-{stamp}.log"
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    env = os.environ.copy()
    env.update({"ANE_MODE": "http", "ANE_PORT": str(port),
                "ANE_KV_CACHE_TOKENS": str(args.context)})
    baseline_swap = monitor.swap_mb()
    started = time.monotonic()
    proc = subprocess.Popen([str(REPO / "scripts/run_qwen35_4b.sh")],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    ready = threading.Event()
    stop_monitor = threading.Event()
    samples = []
    result = {"port": port, "requests": [], "checks": {}, "stop_reason": None}

    def read_output():
        with log_path.open("w") as log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if "http listening on" in line:
                    result["startup_ms"] = round((time.monotonic() - started) * 1000, 1)
                    ready.set()

    def watch():
        critical = 0
        low_critical = 0
        paging = 0
        stalled = 0
        previous = None
        while proc.poll() is None and not stop_monitor.is_set():
            elapsed = time.monotonic() - started
            _, headroom = monitor.memory_headroom()
            vm = monitor.vm_stats()
            sample = {"elapsed_s": round(elapsed, 2), "headroom_gb": headroom,
                      "swap_used_mb": monitor.swap_mb(),
                      "responsiveness_probe_ms": monitor.responsiveness_probe_ms()}
            sample.update(vm)
            sample.update(monitor.ane_sample())
            if previous:
                dt = max(0.001, sample["elapsed_s"] - previous["elapsed_s"])
                for key in ("pageouts", "swapouts", "compressions"):
                    if sample.get(key) is not None and previous.get(key) is not None:
                        sample[key + "_mb_s"] = round(max(0, sample[key] - previous[key]) *
                            sample["page_size"] / 1048576 / dt, 2)
            samples.append(sample)
            previous = sample
            critical = critical + 1 if headroom is not None and headroom < 1 else 0
            low_critical = low_critical + 1 if headroom is not None and headroom < 1.5 else 0
            after_grace = elapsed > max(75, result.get("startup_ms", 0) / 1000 + 12)
            page_rate = max(sample.get("pageouts_mb_s", 0), sample.get("swapouts_mb_s", 0))
            paging = paging + 1 if after_grace and page_rate > 64 else 0
            stalled = stalled + 1 if sample["responsiveness_probe_ms"] > 1000 else 0
            if critical >= 2 or low_critical >= 3 or paging >= 3 or stalled >= 3:
                result["stop_reason"] = ("critical headroom" if critical >= 2 else
                    "headroom below 1.5 GB" if low_critical >= 3 else
                    "heavy paging" if paging >= 3 else "desktop probe stalled")
                proc.terminate()
                return
            time.sleep(0.5)

    reader = threading.Thread(target=read_output, daemon=True)
    watcher = threading.Thread(target=watch, daemon=True)
    reader.start()
    watcher.start()

    def call(method, path, payload=None, timeout=180):
        at = time.monotonic()
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            body = json.dumps(payload) if payload is not None else ""
            connection.request(method, path, body=body,
                               headers={"Content-Type": "application/json"})
            raw = connection.getresponse()
            if payload and payload.get("stream") and raw.status == 200:
                chunks = []
                first_delta_ms = None
                while line := raw.readline():
                    if line.startswith(b"data: "):
                        value = line[6:].decode().strip()
                        if value == "[DONE]":
                            break
                        chunk = json.loads(value)
                        chunks.append(chunk)
                        if first_delta_ms is None and chunk.get("choices") and (
                            chunk["choices"][0]["delta"].get("content") or
                            chunk["choices"][0]["delta"].get("tool_calls")):
                            first_delta_ms = round((time.monotonic() - at) * 1000, 2)
                data = {"chunks": chunks, "text": "".join(
                    c["choices"][0]["delta"].get("content", "") for c in chunks
                    if c.get("choices")),
                    "usage": next((c["usage"] for c in reversed(chunks)
                                   if "usage" in c), None),
                    "ttft_ms": first_delta_ms,
                    "finish_reason": next((c["choices"][0]["finish_reason"]
                        for c in reversed(chunks) if c.get("choices") and
                        c["choices"][0]["finish_reason"]), None)}
            else:
                data = json.loads(raw.read())
            response = {"status": raw.status, "data": data,
                        "elapsed_s": round(time.monotonic() - at, 2)}
            result["requests"].append({"method": method, "path": path,
                                        "payload": payload, "response": response})
            return response
        finally:
            connection.close()

    def check(name, value):
        result["checks"][name] = bool(value)

    try:
        if not ready.wait(timeout=120):
            raise RuntimeError("HTTP server did not become ready")
        time.sleep(12)  # let kernel loading and compression settle before cache checks
        health = call("GET", "/health")
        models = call("GET", "/v1/models")
        check("health", health["status"] == 200 and
              health["data"].get("context_capacity") == args.context)
        check("models", models["status"] == 200 and
              models["data"]["data"][0]["id"] == MODEL_ID)

        ping = {"model": MODEL_ID, "messages": [{"role": "user",
                "content": "Reply with only the word PING."}],
                "max_tokens": 8, "temperature": 0}
        ordinary = call("POST", "/v1/chat/completions", ping)
        streamed = call("POST", "/v1/chat/completions", {**ping, "stream": True})
        check("plain_and_stream_equal", ordinary["data"]["choices"][0]["message"]["content"] ==
              streamed["data"]["text"] == "PING")
        check("stream_usage", streamed["data"]["usage"]["total_tokens"] ==
              ordinary["data"]["usage"]["total_tokens"])
        check("stream_chunks", len(streamed["data"]["chunks"]) >= 3 and
              streamed["data"]["chunks"][0]["choices"][0]["delta"]["role"] == "assistant")
        stopped = call("POST", "/v1/chat/completions", {**ping, "stop": "NG"})
        check("stop_sequence", stopped["data"]["choices"][0]["message"]["content"] == "PI" and
              stopped["data"]["choices"][0]["finish_reason"] == "stop")
        stopped_stream = call("POST", "/v1/chat/completions",
                              {**ping, "stop": "NG", "stream": True})
        check("stream_stop_sequence", stopped_stream["data"]["text"] == "PI" and
              stopped_stream["data"]["finish_reason"] == "stop")

        ledger = (PROJECT / "benchmarks/context-prompts-20261206-154625/512.txt").read_text()
        first_messages = [{"role": "user", "content": ledger}]
        first = call("POST", "/v1/chat/completions",
                     {**ping, "messages": first_messages, "max_tokens": 40})
        first_text = first["data"]["choices"][0]["message"]["content"]
        second_messages = first_messages + [
            {"role": "assistant", "content": first_text},
            {"role": "user", "content": "What is seven multiplied by eight? Answer with digits."}]
        second = call("POST", "/v1/chat/completions",
                      {**ping, "messages": second_messages, "max_tokens": 16})
        check("chat_prefix_hit", second["data"]["ane_cache"]["reused_prompt_tokens"] > 400)
        check("second_turn", "56" in second["data"]["choices"][0]["message"]["content"])
        shortened = call("POST", "/v1/chat/completions",
                         {**ping, "messages": first_messages, "max_tokens": 8})
        check("shortened_history_reset", shortened["data"]["ane_cache"]["reused_prompt_tokens"] == 0)
        branch_messages = first_messages + [
            {"role": "assistant", "content": first_text},
            {"role": "user", "content": "What is six multiplied by seven? Answer with digits."}]
        branch = call("POST", "/v1/chat/completions",
                      {**ping, "messages": branch_messages, "max_tokens": 16})
        check("conversation_branch_reused", branch["data"]["ane_cache"]["reused_prompt_tokens"] > 400)
        edited_messages = [{"role": "user", "content": ledger.replace("K0001", "K9999", 1)}]
        edited = call("POST", "/v1/chat/completions",
                      {**ping, "messages": edited_messages, "max_tokens": 8})
        check("edited_history_reset", edited["data"]["ane_cache"]["reused_prompt_tokens"] == 0)

        system_a = [{"role": "system", "content": "Answer plainly."}, ping["messages"][0]]
        system_b = [{"role": "system", "content": "Answer in lowercase."}, ping["messages"][0]]
        call("POST", "/v1/chat/completions", {**ping, "messages": system_a})
        changed = call("POST", "/v1/chat/completions", {**ping, "messages": system_b})
        check("changed_system_reset", changed["data"]["ane_cache"]["reused_prompt_tokens"] == 0)

        tool = {"type": "function", "function": {"name": "get_weather",
            "description": "Get current weather for a city", "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}},
                "required": ["city"]}}}
        tool_prompt = [{"role": "user", "content":
            "Call get_weather for London now. Use the tool rather than answering directly."}]
        tool_request = {**ping, "messages": tool_prompt, "tools": [tool],
                        "tool_choice": "required", "max_tokens": 128}
        tool_result = call("POST", "/v1/chat/completions", tool_request)
        tool_choice = tool_result["data"]["choices"][0]
        calls = tool_choice["message"].get("tool_calls", [])
        check("tool_call", tool_choice["finish_reason"] == "tool_calls" and
              len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and
              json.loads(calls[0]["function"]["arguments"])["city"] == "London")
        followup_messages = tool_prompt + [
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": calls[0]["id"],
             "content": '{"city":"London","condition":"sunny","temperature_c":20}'},
        ]
        followup = call("POST", "/v1/chat/completions",
                        {**tool_request, "messages": followup_messages,
                         "tools": [tool], "tool_choice": "auto", "max_tokens": 64})
        check("tool_result_followup", followup["status"] == 200 and
              bool(followup["data"]["choices"][0]["message"].get("content")))
        check("tool_prefix_hit", followup["data"]["ane_cache"]["reused_prompt_tokens"] > 0)
        call("POST", "/v1/chat/completions", tool_request)
        tool_modified = json.loads(json.dumps(tool))
        tool_modified["function"]["description"] = "Return a city weather report"
        modified = call("POST", "/v1/chat/completions",
                        {**tool_request, "tools": [tool_modified]})
        check("modified_tools_reset", modified["data"]["ane_cache"]["reused_prompt_tokens"] == 0)
        broad_tools = []
        for index in range(16):
            broad_tools.append({"type": "function", "function": {
                "name": f"workspace_lookup_{index}",
                "description": "Search one workspace source for exact records and return a concise citation.",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string", "description": "Search phrase"},
                    "scope": {"type": "string", "description": "Folder or source"}},
                    "required": ["query"]}}})
        memory_text = ("Remember that the user prefers concise factual answers "
                       "and local files on the external SSD. ") * 24
        realistic = call("POST", "/v1/chat/completions", {**ping,
            "messages": [{"role": "system", "content": memory_text},
                         {"role": "user", "content": "What is 7 times 8?"}],
            "tools": broad_tools, "tool_choice": "auto", "max_tokens": 16})
        check("large_tools_and_memory", realistic["status"] == 200 and
              realistic["data"]["usage"]["prompt_tokens"] > 1000)

        unrelated = call("POST", "/v1/chat/completions", ping)
        check("unrelated_reset", unrelated["data"]["ane_cache"]["reused_prompt_tokens"] == 0)
        call("POST", "/v1/chat/completions", {**ping, "cache_control": "no_store"})
        no_store = call("POST", "/v1/chat/completions", ping)
        check("no_store_reset", no_store["data"]["ane_cache"]["reused_prompt_tokens"] == 0)
        overflow = call("POST", "/v1/chat/completions", {**ping, "max_tokens": args.context})
        check("context_rejected", overflow["status"] == 422)

        before = call("GET", "/health")["data"]["cancellations"]
        long_prompt = (PROJECT / "benchmarks/context-prompts-20261206-154625/2048.txt").read_text()
        cancel_request = {**ping, "messages": [{"role": "user", "content": long_prompt}],
                          "max_tokens": 64, "stream": True}
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        body = json.dumps(cancel_request).encode()
        sock.sendall(("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                      f"Content-Length: {len(body)}\r\nContent-Type: application/json\r\n\r\n").encode() + body)
        sock.settimeout(30)
        received = b""
        while b"data: " not in received:
            chunk = sock.recv(4096)
            if not chunk:
                raise RuntimeError("stream closed before cancellation probe")
            received += chunk
        sock.close()
        result["cancel_header_bytes"] = len(received)
        after = before
        for _ in range(40):
            time.sleep(0.5)
            after = call("GET", "/health")["data"]["cancellations"]
            if after > before:
                break
        check("cancelled_prefill", after > before)
        after_cancel = call("POST", "/v1/chat/completions", ping)
        check("post_cancel_reset", after_cancel["status"] == 200 and
              after_cancel["data"]["ane_cache"]["reused_prompt_tokens"] == 0)

        long_request = {**ping, "messages": [{"role": "user", "content":
            "List the numbers from one to forty, separated by commas."}], "max_tokens": 96}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            one = executor.submit(call, "POST", "/v1/chat/completions", long_request)
            time.sleep(0.2)
            two = executor.submit(call, "POST", "/v1/chat/completions", ping)
            time.sleep(0.5)
            queue_health = call("GET", "/health")
            first_queued, second_queued = one.result(), two.result()
        check("queue_observed", queue_health["data"].get("queued_requests", 0) >= 1)
        check("single_session_queue", first_queued["status"] == 200 and
              second_queued["status"] == 200 and
              second_queued["data"]["choices"][0]["message"]["content"] == "PING")
        if args.openclaw:
            config = json.loads((PROJECT / "cache/tmp/phase4-openclaw-config.json").read_text())
            provider = config["models"]["providers"]["ane-local"]
            provider["baseUrl"] = f"http://127.0.0.1:{port}/v1"
            provider.pop("localService", None)  # do not start an unmonitored server
            provider["models"][0]["contextWindow"] = args.context
            agent_config = config["agents"]["entries"]["ane-local"]
            agent_config["skills"] = []
            agent_config["tools"] = {"profile": "coding", "allow":
                                     ["read", "exec", "memory_search", "memory_get"]}
            isolated_config = PROJECT / f"cache/tmp/phase4-openclaw-{stamp}.json"
            isolated_config.write_text(json.dumps(config, indent=2) + "\n")
            isolated_env = os.environ.copy()
            isolated_env["OPENCLAW_CONFIG_PATH"] = str(isolated_config)
            isolated_env["OPENCLAW_STATE_DIR"] = str(PROJECT / "cache/tmp/phase4-openclaw-state")
            agent = subprocess.run([
                "/opt/homebrew/opt/node@24/bin/node",
                "/opt/homebrew/lib/node_modules/openclaw/openclaw.mjs",
                "agent", "--local", "--agent", "ane-local", "--json", "--timeout", "180",
                "--session-key", f"agent:ane-local:phase4-{stamp}",
                "--message", "Reply with only the word PING."],
                cwd=REPO, env=isolated_env, capture_output=True, text=True, timeout=200)
            result["openclaw"] = {"exit_code": agent.returncode,
                                  "stdout": agent.stdout, "stderr": agent.stderr,
                                  "config_path": str(isolated_config)}
            check("openclaw_agent", agent.returncode == 0 and "PING" in agent.stdout)
        shutdown = call("POST", "/shutdown")
        check("graceful_shutdown", shutdown["status"] == 200)
    except Exception as error:
        result["client_error"] = repr(error)
    finally:
        if proc.poll() is None and not result["checks"].get("graceful_shutdown"):
            try:
                call("POST", "/shutdown")
            except Exception:
                proc.terminate()
        try:
            result["returncode"] = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            result["returncode"] = proc.wait()
            result["stop_reason"] = result["stop_reason"] or "shutdown timeout"
        stop_monitor.set()
        reader.join(timeout=2)
        watcher.join(timeout=2)
        result["total_s"] = round(time.monotonic() - started, 2)
        result["headroom_min_gb"] = min((s["headroom_gb"] for s in samples
                                         if s["headroom_gb"] is not None), default=None)
        result["swap_delta_mb"] = (max((s["swap_used_mb"] - baseline_swap
                                       for s in samples if s["swap_used_mb"] is not None),
                                       default=None) if baseline_swap is not None else None)
        result["ane_peak_pct"] = max((s.get("ane_utilization_pct", 0)
                                      for s in samples), default=0)
        result["samples"] = samples
        result["all_passed"] = (all(result["checks"].values()) and
                                result.get("client_error") is None and
                                result["returncode"] == 0 and
                                result["stop_reason"] is None)
        report_path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({key: value for key, value in result.items()
                          if key not in ("requests", "samples", "openclaw")}, indent=2))
        print(f"Report: {report_path}\nLog: {log_path}")
        raise SystemExit(0 if result["all_passed"] else 1)


if __name__ == "__main__":
    main()
