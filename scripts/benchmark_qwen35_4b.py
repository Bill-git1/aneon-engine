#!/usr/bin/env python3
"""Run one bounded Qwen inference and record system telemetry as JSON."""

import argparse
import json
import re
import subprocess
import threading
import time
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent
PROJECT = REPO.parent


def command_output(*args):
    return subprocess.run(args, capture_output=True, text=True, timeout=8).stdout


def swap_mb():
    match = re.search(r"used = ([\d.]+)M", command_output("/usr/sbin/sysctl", "vm.swapusage"))
    return float(match.group(1)) if match else None


def free_percent():
    match = re.search(r"memory free percentage: (\d+)%", command_output("/usr/bin/memory_pressure", "-Q"))
    return int(match.group(1)) if match else None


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


def run(prompt, tokens, max_swap_mb):
    model = PROJECT / "models/Qwen3.5-4B"
    if len(list(model.glob("model.safetensors-*.safetensors"))) != 2:
        raise SystemExit("Original Qwen3.5-4B shards are not complete")
    output_dir = PROJECT / "benchmarks"
    output_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = output_dir / f"qwen35-4b-{stamp}.log"
    json_path = output_dir / f"qwen35-4b-{stamp}.json"
    cmd = [str(REPO / "scripts/run_qwen35_4b.sh"), prompt, str(tokens)]
    baseline_telemetry = ane_sample()
    base_swap = swap_mb()
    started = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    load_ms = None

    def read_output():
        nonlocal load_ms
        with log_path.open("w") as log:
            for line in proc.stdout:
                if line.startswith('Prompt: "') and load_ms is None:
                    load_ms = (time.monotonic() - started) * 1000
                lines.append(line)
                log.write(line)
                log.flush()

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    samples = []
    stop_reason = None
    while proc.poll() is None:
        sample = {"elapsed_s": round(time.monotonic() - started, 2),
                  "swap_used_mb": swap_mb(), "free_memory_pct": free_percent(),
                  "thermal_status": command_output("/usr/bin/pmset", "-g", "therm").strip(),
                  "memory_pressure_level": command_output("/usr/sbin/sysctl", "-n", "vm.memory_pressure").strip()}
        sample.update(process_stats(proc.pid))
        sample.update(ane_sample())
        samples.append(sample)
        if sample["free_memory_pct"] is not None and sample["free_memory_pct"] < 10:
            stop_reason = "memory free below 10%"
        if (base_swap is not None and sample["swap_used_mb"] is not None
                and sample["swap_used_mb"] - base_swap > max_swap_mb):
            stop_reason = f"swap increased by over {max_swap_mb} MB"
        if "No thermal warning" not in sample["thermal_status"]:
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
    total_s = time.monotonic() - started
    log_text = "".join(lines)
    prompt_match = re.search(r"Prompt: (\d+) tokens, ([\d.]+) tokens-per-sec", log_text)
    generation_match = re.search(r"Generation: (\d+) tokens, ([\d.]+) tokens-per-sec", log_text)
    valid_generation = bool(prompt_match and generation_match
                            and int(prompt_match.group(1)) > 0
                            and int(generation_match.group(1)) > 0
                            and "Forward failed" not in log_text)
    result = {
        "command": cmd, "returncode": returncode, "stop_reason": stop_reason,
        "max_swap_mb": max_swap_mb,
        "valid_generation": valid_generation,
        "generation_completed_before_stop": bool(valid_generation and stop_reason),
        "baseline_telemetry": baseline_telemetry,
        "startup_ms_to_prompt": round(load_ms, 1) if load_ms is not None else None,
        "total_s": round(total_s, 2),
        "prompt_tokens": int(prompt_match.group(1)) if prompt_match else None,
        "prompt_tps": float(prompt_match.group(2)) if prompt_match else None,
        "generation_tokens": int(generation_match.group(1)) if generation_match else None,
        "generation_tps": float(generation_match.group(2)) if generation_match else None,
        "ane_utilization_peak_pct": max((s.get("ane_utilization_pct", 0) for s in samples), default=0),
        "ane_power_peak_watts": max((s.get("ane_power_watts", 0) for s in samples), default=0),
        "gpu_active_peak_pct": max((s.get("gpu_active_pct", 0) for s in samples), default=0),
        "gpu_power_peak_watts": max((s.get("gpu_power_watts", 0) for s in samples), default=0),
        "rss_peak_mb": max((s.get("rss_mb", 0) for s in samples), default=0),
        "swap_delta_mb": round(max((s["swap_used_mb"] - base_swap for s in samples
                                    if s["swap_used_mb"] is not None), default=0), 1) if base_swap is not None else None,
        "log": str(log_path), "samples": samples,
    }
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
    print(f"Telemetry: {json_path}")
    return returncode if returncode else (0 if valid_generation else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Reply in one sentence: What is the capital of France?")
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--max-swap-mb", type=int, default=3072)
    args = parser.parse_args()
    raise SystemExit(run(args.prompt, args.tokens, args.max_swap_mb))
