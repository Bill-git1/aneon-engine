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


def run(prompt, tokens, min_headroom_gb, max_paging_mb_s, load_grace_s):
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
    low_headroom = 0
    heavy_paging = 0
    critical_headroom = 0
    while proc.poll() is None:
        elapsed = time.monotonic() - started
        vm = vm_stats()
        free_pct, headroom_gb = memory_headroom()
        sample = {"elapsed_s": round(time.monotonic() - started, 2),
                  "phase": "loading" if load_ms is None else "inference",
                  "swap_used_mb": swap_mb(), "free_memory_pct": free_pct,
                  "headroom_gb": headroom_gb, "root_free_gb": root_free_gb(),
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
        after_grace = elapsed >= load_grace_s or load_ms is not None
        low_headroom = low_headroom + 1 if after_grace and headroom_gb is not None and headroom_gb < min_headroom_gb else 0
        paging_rate = max(sample.get("pageouts_mb_s", 0), sample.get("swapouts_mb_s", 0))
        heavy_paging = heavy_paging + 1 if after_grace and paging_rate > max_paging_mb_s else 0
        if critical_headroom >= 2:
            stop_reason = "critical reclaimable memory headroom for two samples"
        elif low_headroom >= 3:
            stop_reason = "reclaimable memory headroom below target for three samples"
        elif heavy_paging >= 3:
            stop_reason = "heavy paging for three samples"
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
        "safety_policy": {"min_headroom_gb": min_headroom_gb,
                          "max_paging_mb_s": max_paging_mb_s,
                          "load_grace_s": load_grace_s,
                          "critical_headroom_gb": 1, "root_free_floor_gb": 3},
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
        "headroom_min_gb": min((s["headroom_gb"] for s in samples if s["headroom_gb"] is not None), default=None),
        "paging_peak_mb_s": max((max(s.get("pageouts_mb_s", 0), s.get("swapouts_mb_s", 0)) for s in samples), default=0),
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
    parser.add_argument("--min-headroom-gb", type=float, default=3)
    parser.add_argument("--max-paging-mb-s", type=float, default=64)
    parser.add_argument("--load-grace-s", type=float, default=75)
    args = parser.parse_args()
    raise SystemExit(run(args.prompt, args.tokens, args.min_headroom_gb,
                         args.max_paging_mb_s, args.load_grace_s))
