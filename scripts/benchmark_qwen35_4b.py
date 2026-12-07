#!/usr/bin/env python3
"""Run one bounded Qwen inference and record system telemetry as JSON."""

import argparse
import http.client
import json
import os
import re
import socket
import statistics
import subprocess
import threading
import time
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent
PROJECT = REPO.parent


def command_output(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=8).stdout
    except subprocess.TimeoutExpired:
        return ""


def responsiveness_probe_ms():
    started = time.monotonic()
    try:
        subprocess.run(("/usr/bin/true",), capture_output=True, timeout=3)
    except subprocess.TimeoutExpired:
        return 3000.0
    return round((time.monotonic() - started) * 1000, 2)


def swap_mb():
    match = re.search(r"used = ([\d.]+)M", command_output("/usr/sbin/sysctl", "vm.swapusage"))
    return float(match.group(1)) if match else None


def memory_headroom():
    raw = command_output("/usr/bin/memory_pressure", "-Q")
    match = re.search(r"memory free percentage: (\d+)%", raw, re.I)
    total = re.search(r"The system has (\d+)", raw)
    free_pct = int(match.group(1)) if match else None
    total_gb = int(total.group(1)) / (1024 ** 3) if total else None
    return free_pct, (round(free_pct * total_gb / 100, 2)
                      if free_pct is not None and total_gb else None)


def vm_stats():
    raw = command_output("/usr/bin/vm_stat")
    page_size = re.search(r"page size of (\d+) bytes", raw)
    values = {name: int(count) for name, count in
              re.findall(r'^([^:\n]+):\s+(\d+)\.?$', raw, re.M)}
    return {"page_size": int(page_size.group(1)) if page_size else 16384,
            "pageouts": values.get("Pageouts"), "swapouts": values.get("Swapouts"),
            "swapins": values.get("Swapins"), "compressions": values.get("Compressions"),
            "decompressions": values.get("Decompressions"),
            "compressed_pages": values.get("Pages occupied by compressor")}


def root_free_gb():
    import shutil
    return round(shutil.disk_usage("/").free / (1024 ** 3), 2)


def process_stats(pid):
    raw = command_output("/bin/ps", "-o", "rss=,%cpu=", "-p", str(pid)).split()
    return {"rss_mb": int(raw[0]) / 1024, "cpu_pct": float(raw[1])} if len(raw) == 2 else {}


def ane_sample():
    binary = PROJECT / "tools/aneperf"
    if not binary.exists():
        return {}
    try:
        return json.loads(command_output(str(binary), "--json", "--interval", "1s"))
    except (ValueError, subprocess.TimeoutExpired):
        return {}


def run(prompt, tokens, min_headroom_gb, max_paging_mb_s, load_grace_s,
        postload_grace_s,
        server=False, requests=1, token_sequence=None, prompt_sequence=None,
        request_sequence=None, http_mode=False):
    model = PROJECT / "models/Qwen3.5-4B"
    if len(list(model.glob("model.safetensors-*.safetensors"))) != 2:
        raise SystemExit("Original Qwen3.5-4B shards are not complete")
    output_dir = PROJECT / "benchmarks"
    output_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = output_dir / f"qwen35-4b-{stamp}.log"
    json_path = output_dir / f"qwen35-4b-{stamp}.json"
    cmd = [str(REPO / "scripts/run_qwen35_4b.sh")]
    env = os.environ.copy()
    server_port = None
    if server:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            server_port = reservation.getsockname()[1]
        env.update({"ANE_MODE": "http" if http_mode else "serve",
                    "ANE_PORT": str(server_port)})
    else:
        cmd.extend((prompt, str(tokens)))
    baseline_telemetry = ane_sample()
    base_swap = swap_mb()
    started = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    lines = []
    load_ms = None
    ready = threading.Event()
    request_results = []
    client_error = None

    def read_output():
        nonlocal load_ms
        with log_path.open("w") as log:
            for line in proc.stdout:
                if ((line.startswith('Prompt: "') or
                     (server and (("http listening on" if http_mode else
                                   "serve listening on") in line))) and load_ms is None):
                    load_ms = (time.monotonic() - started) * 1000
                    ready.set()
                lines.append(line)
                log.write(line)
                log.flush()

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()

    def client_worker():
        nonlocal client_error
        if not ready.wait(timeout=120):
            client_error = "server did not become ready"
            if proc.poll() is None:
                proc.terminate()
            return
        try:
            prior_responses = {}
            for number in range(1, requests + 1):
                requested_tokens = token_sequence[number - 1] if token_sequence else tokens
                request_prompt = prompt_sequence[number - 1] if prompt_sequence else prompt
                if http_mode:
                    request = (dict(request_sequence[number - 1]) if request_sequence else
                               {"model": "qwen3.5-4b-ane",
                                "messages": [{"role": "user", "content": request_prompt}],
                                "max_tokens": requested_tokens, "temperature": 0,
                                "stream": False})
                    replace_from = request.pop("replace_response_from", None)
                    if replace_from is not None:
                        prior = prior_responses[replace_from]
                        prior_text = (prior.get("text") if prior.get("stream") else
                                      prior["choices"][0]["message"].get("content", ""))
                        def replace_prior(value):
                            if isinstance(value, str):
                                return value.replace("__PRIOR_ASSISTANT__", prior_text)
                            if isinstance(value, list):
                                return [replace_prior(item) for item in value]
                            if isinstance(value, dict):
                                return {key: replace_prior(item) for key, item in value.items()}
                            return value
                        request = replace_prior(request)
                    request_prompt = json.dumps(request.get("messages", []))
                    requested_tokens = request.get("max_tokens", tokens)
                    at = time.monotonic()
                    connection = http.client.HTTPConnection("127.0.0.1", server_port,
                        timeout=max(120, len(request_prompt) / 10, requested_tokens / 3))
                    try:
                        connection.request("POST", "/v1/chat/completions",
                                           body=json.dumps(request),
                                           headers={"Content-Type": "application/json"})
                        raw = connection.getresponse()
                        if request.get("stream") and raw.status == 200:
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
                            response = {"stream": True, "chunks": chunks,
                                        "text": "".join(c["choices"][0]["delta"].get("content", "")
                                                      for c in chunks if c.get("choices")),
                                        "usage": next((c["usage"] for c in reversed(chunks)
                                                       if "usage" in c), None),
                                        "finish_reason": next((c["choices"][0]["finish_reason"]
                                                               for c in reversed(chunks)
                                                               if c.get("choices") and
                                                               c["choices"][0]["finish_reason"]), None),
                                        "ttft_ms": first_delta_ms}
                        else:
                            response = json.loads(raw.read())
                        response["http_status"] = raw.status
                    finally:
                        connection.close()
                    request_results.append({"elapsed_s": round(time.monotonic() - at, 2),
                                            "requested_tokens": requested_tokens,
                                            "prompt_chars": len(request_prompt),
                                            "response": response})
                    prior_responses[number] = response
                    if raw.status != 200:
                        break
                    continue
                request = {"id": number, "prompt": request_prompt, "max_tokens": requested_tokens,
                           "temp": 0, "top_k": 1, "top_p": 1,
                           "presence_penalty": 0, "repeat_penalty": 1}
                if request_sequence:
                    request.pop("prompt")
                    request.update(request_sequence[number - 1])
                    replace_from = request.pop("replace_response_from", None)
                    if replace_from is not None:
                        if replace_from not in prior_responses or not isinstance(request.get("formatted_prompt"), str):
                            raise ValueError("replace_response_from requires a prior response and formatted_prompt")
                        request["formatted_prompt"] = request["formatted_prompt"].replace(
                            "__PRIOR_ASSISTANT__", prior_responses[replace_from]["text"])
                    request_prompt = request.get("prompt", request.get("formatted_prompt", ""))
                    requested_tokens = request.get("max_tokens", tokens)
                at = time.monotonic()
                with socket.create_connection(("127.0.0.1", server_port), timeout=30) as sock:
                    sock.settimeout(max(120, len(request_prompt) / 10,
                                        requested_tokens / 3))
                    sock.sendall((json.dumps(request) + "\n").encode())
                    response = json.loads(sock.makefile("r").readline())
                request_results.append({"elapsed_s": round(time.monotonic() - at, 2),
                                        "requested_tokens": requested_tokens,
                                        "prompt_chars": len(request_prompt),
                                        "response": response})
                prior_responses[number] = response
                if not response.get("ok"):
                    break
        except (OSError, ValueError) as exc:
            client_error = str(exc)
        finally:
            if proc.poll() is None:
                try:
                    if http_mode:
                        connection = http.client.HTTPConnection("127.0.0.1", server_port, timeout=10)
                        connection.request("POST", "/shutdown", body="")
                        shutdown = json.loads(connection.getresponse().read())
                        connection.close()
                        if shutdown.get("status") != "shutting_down":
                            client_error = "HTTP server rejected shutdown"
                    else:
                        with socket.create_connection(("127.0.0.1", server_port), timeout=10) as sock:
                            sock.sendall(b'{"shutdown":true}\n')
                            shutdown = json.loads(sock.makefile("r").readline())
                            if not shutdown.get("ok"):
                                client_error = "server rejected shutdown"
                except (OSError, ValueError) as exc:
                    client_error = client_error or f"shutdown failed: {exc}"

    client = threading.Thread(target=client_worker, daemon=True) if server else None
    if client:
        client.start()
    samples = []
    stop_reason = None
    low_headroom = 0
    sustained_critical_headroom = 0
    heavy_paging = 0
    critical_headroom = 0
    slow_system = 0
    missing_memory = 0
    while proc.poll() is None:
        elapsed = time.monotonic() - started
        vm = vm_stats()
        free_pct, headroom_gb = memory_headroom()
        sample = {"elapsed_s": round(time.monotonic() - started, 2),
                  "phase": "loading" if load_ms is None else "inference",
                  "swap_used_mb": swap_mb(), "free_memory_pct": free_pct,
                  "headroom_gb": headroom_gb, "root_free_gb": root_free_gb(),
                  "responsiveness_probe_ms": responsiveness_probe_ms(),
                  "thermal_status": command_output("/usr/bin/pmset", "-g", "therm").strip(),
                  "memory_pressure_level": command_output("/usr/sbin/sysctl", "-n", "vm.memory_pressure").strip()}
        sample.update(vm)
        if samples:
            previous = samples[-1]
            dt = max(0.001, sample["elapsed_s"] - previous["elapsed_s"])
            for key in ("pageouts", "swapouts", "swapins", "compressions", "decompressions"):
                if sample.get(key) is not None and previous.get(key) is not None:
                    sample[key + "_mb_s"] = round(max(0, sample[key] - previous[key]) * sample["page_size"] / 1048576 / dt, 2)
        sample.update(process_stats(proc.pid))
        sample.update(ane_sample())
        samples.append(sample)
        critical_headroom = critical_headroom + 1 if headroom_gb is not None and headroom_gb < 1 else 0
        sustained_critical_headroom = (sustained_critical_headroom + 1
                                      if headroom_gb is not None and headroom_gb < 1.5 else 0)
        after_grace = (elapsed >= load_grace_s or
                       (load_ms is not None and
                        elapsed >= load_ms / 1000 + postload_grace_s))
        # The configured headroom is an operating target, not an abort line.
        # Stable swap and brief compression are acceptable; terminate on
        # sustained critical headroom, paging, or responsiveness loss below.
        low_headroom = low_headroom + 1 if after_grace and headroom_gb is not None and headroom_gb < min_headroom_gb else 0
        paging_rate = max(sample.get("pageouts_mb_s", 0), sample.get("swapouts_mb_s", 0))
        heavy_paging = heavy_paging + 1 if after_grace and paging_rate > max_paging_mb_s else 0
        slow_system = slow_system + 1 if sample["responsiveness_probe_ms"] > 1000 else 0
        missing_memory = missing_memory + 1 if after_grace and headroom_gb is None else 0
        if critical_headroom >= 2:
            stop_reason = "critical reclaimable memory headroom for two samples"
        elif sustained_critical_headroom >= 3:
            stop_reason = "reclaimable memory headroom below 1.5 GB for three samples"
        elif heavy_paging >= 3:
            stop_reason = "heavy paging for three samples"
        elif slow_system >= 3:
            stop_reason = "system process launch stalled for three samples"
        elif missing_memory >= 3:
            stop_reason = "memory headroom telemetry unavailable for three samples"
        elif sample["root_free_gb"] < 3:
            stop_reason = "internal startup volume below 3 GB free"
        if "thermal warning level" in sample["thermal_status"].lower() and "No thermal warning" not in sample["thermal_status"]:
            stop_reason = "macOS reported a thermal warning"
        if stop_reason:
            proc.terminate()
            break
        time.sleep(0.5)
    try:
        returncode = proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        returncode = proc.wait()
        stop_reason = stop_reason or "termination timeout"
    reader.join(timeout=2)
    if client:
        client.join(timeout=2)
    total_s = time.monotonic() - started
    log_text = "".join(lines)
    prompt_match = re.search(r"Prompt: (\d+) tokens, ([\d.]+) tokens-per-sec", log_text)
    generation_match = re.search(r"Generation: (\d+) tokens, ([\d.]+) tokens-per-sec", log_text)
    valid_generation = (len(request_results) == requests and client_error is None and
                        all((r["response"].get("http_status") == 200 and
                             (r["response"].get("usage") or {}).get("completion_tokens", 0) > 0)
                            if http_mode else
                            (r["response"].get("ok") and
                             r["response"].get("generation_tokens", 0) > 0)
                            for r in request_results)) if server else bool(
                                prompt_match and generation_match
                                and int(prompt_match.group(1)) > 0
                                and int(generation_match.group(1)) > 0
                                and "Forward failed" not in log_text)
    first_response = request_results[0]["response"] if request_results else {}
    inference_samples = [s for s in samples if s["phase"] == "inference"]
    steady_samples = inference_samples[len(inference_samples) // 2:] if inference_samples else []

    def steady_median(key):
        values = [s[key] for s in steady_samples if s.get(key) is not None]
        return round(statistics.median(values), 2) if values else None

    result = {
        "command": cmd, "returncode": returncode, "stop_reason": stop_reason,
        "server": server, "http_mode": http_mode, "server_port": server_port,
        "requests": requests if server else 1,
        "token_sequence": token_sequence,
        "prompt_sequence_count": len(prompt_sequence) if prompt_sequence else None,
        "request_sequence_count": len(request_sequence) if request_sequence else None,
        "request_results": request_results if server else None, "client_error": client_error,
        "safety_policy": {"min_headroom_gb": min_headroom_gb,
                          "max_paging_mb_s": max_paging_mb_s,
                          "load_grace_s": load_grace_s,
                          "postload_grace_s": postload_grace_s,
                          "critical_headroom_gb": 1,
                          "sustained_critical_headroom_gb": 1.5,
                          "root_free_floor_gb": 3},
        "valid_generation": valid_generation,
        "generation_completed_before_stop": bool(valid_generation and stop_reason),
        "baseline_telemetry": baseline_telemetry,
        "startup_ms_to_prompt": round(load_ms, 1) if load_ms is not None else None,
        "ttft_ms": first_response.get("ttft_ms") if server else None,
        "total_s": round(total_s, 2),
        "prompt_tokens": ((first_response.get("usage") or {}).get("prompt_tokens") if http_mode else
                          first_response.get("prompt_tokens")) if server else
            (int(prompt_match.group(1)) if prompt_match else None),
        "prompt_tps": first_response.get("prompt_tps") if server else
            (float(prompt_match.group(2)) if prompt_match else None),
        "generation_tokens": ((first_response.get("usage") or {}).get("completion_tokens") if http_mode else
                              first_response.get("generation_tokens")) if server else
            (int(generation_match.group(1)) if generation_match else None),
        "generation_tps": first_response.get("generation_tps") if server else
            (float(generation_match.group(2)) if generation_match else None),
        "ane_utilization_peak_pct": max((s.get("ane_utilization_pct", 0) for s in samples), default=0),
        "ane_power_peak_watts": max((s.get("ane_power_watts", 0) for s in samples), default=0),
        "gpu_active_peak_pct": max((s.get("gpu_active_pct", 0) for s in samples), default=0),
        "gpu_power_peak_watts": max((s.get("gpu_power_watts", 0) for s in samples), default=0),
        "rss_peak_mb": max((s.get("rss_mb", 0) for s in samples), default=0),
        "steady_rss_mb": steady_median("rss_mb"),
        "steady_headroom_gb": steady_median("headroom_gb"),
        "steady_swap_used_mb": steady_median("swap_used_mb"),
        "steady_swapouts_mb_s": steady_median("swapouts_mb_s"),
        "steady_ane_utilization_pct": steady_median("ane_utilization_pct"),
        "steady_gpu_active_pct": steady_median("gpu_active_pct"),
        "steady_cpu_pct": steady_median("cpu_pct"),
        "steady_ane_power_watts": steady_median("ane_power_watts"),
        "steady_gpu_power_watts": steady_median("gpu_power_watts"),
        "steady_compressions_mb_s": steady_median("compressions_mb_s"),
        "steady_responsiveness_probe_ms": steady_median("responsiveness_probe_ms"),
        "headroom_min_gb": min((s["headroom_gb"] for s in samples if s["headroom_gb"] is not None), default=None),
        "headroom_below_target_samples": sum(
            s["headroom_gb"] is not None and s["headroom_gb"] < min_headroom_gb
            for s in samples if s["phase"] == "inference"),
        "root_free_min_gb": min((s["root_free_gb"] for s in samples), default=None),
        "paging_peak_mb_s": max((max(s.get("pageouts_mb_s", 0), s.get("swapouts_mb_s", 0)) for s in samples), default=0),
        "swap_delta_mb": round(max((s["swap_used_mb"] - base_swap for s in samples
                                    if s["swap_used_mb"] is not None), default=0), 1) if base_swap is not None else None,
        "log": str(log_path), "samples": samples,
    }
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("samples", "request_results")}, indent=2))
    print(f"Telemetry: {json_path}")
    return returncode if returncode else (0 if valid_generation else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Reply in one sentence: What is the capital of France?")
    parser.add_argument("--prompt-file", type=Path, help="Read the raw user prompt from a UTF-8 file")
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--min-headroom-gb", type=float, default=3)
    parser.add_argument("--max-paging-mb-s", type=float, default=64)
    parser.add_argument("--load-grace-s", type=float, default=75)
    parser.add_argument("--postload-grace-s", type=float, default=12)
    parser.add_argument("--server", action="store_true", help="Benchmark the resident one-session server")
    parser.add_argument("--http", action="store_true", help="Benchmark the OpenAI-compatible HTTP server")
    parser.add_argument("--requests", type=int, default=5, help="Sequential server requests")
    parser.add_argument("--token-sequence", help="Comma-separated output limits for resident server requests")
    parser.add_argument("--prompt-sequence-file", type=Path,
                        help="JSON array of prompts for sequential resident requests")
    parser.add_argument("--request-sequence-file", type=Path,
                        help="JSON array of full request objects for sequential resident requests")
    args = parser.parse_args()
    if args.http:
        args.server = True
    if args.prompt_file:
        args.prompt = args.prompt_file.read_text()
    sequence = ([int(x) for x in args.token_sequence.split(",")]
                if args.token_sequence else None)
    prompt_sequence = json.loads(args.prompt_sequence_file.read_text()) if args.prompt_sequence_file else None
    request_sequence = json.loads(args.request_sequence_file.read_text()) if args.request_sequence_file else None
    if sequence and (not args.server or any(x <= 0 for x in sequence)):
        parser.error("--token-sequence requires --server and positive token counts")
    if args.requests <= 0:
        parser.error("--requests must be positive")
    if prompt_sequence is not None and (not args.server or not isinstance(prompt_sequence, list)
                                        or not prompt_sequence or
                                        not all(isinstance(x, str) for x in prompt_sequence)):
        parser.error("--prompt-sequence-file requires --server and a nonempty JSON string array")
    if sequence and prompt_sequence and len(sequence) != len(prompt_sequence):
        parser.error("token and prompt sequences must have equal length")
    if request_sequence is not None and (
        not args.server or not isinstance(request_sequence, list) or not request_sequence or
        any(not isinstance(req, dict) or
            (not isinstance(req.get("messages"), list) if args.http else
             (isinstance(req.get("prompt"), str) == isinstance(req.get("formatted_prompt"), str)))
            for req in request_sequence)
    ):
        parser.error("--request-sequence-file requires --server and requests with exactly one prompt field")
    if request_sequence is not None and (sequence or prompt_sequence):
        parser.error("--request-sequence-file cannot be combined with prompt or token sequences")
    request_count = (len(request_sequence) if request_sequence else
                     len(sequence) if sequence else
                     len(prompt_sequence) if prompt_sequence else args.requests)
    raise SystemExit(run(args.prompt, args.tokens, args.min_headroom_gb,
                         args.max_paging_mb_s, args.load_grace_s,
                         args.postload_grace_s,
                         args.server, request_count, sequence, prompt_sequence,
                         request_sequence, args.http))
