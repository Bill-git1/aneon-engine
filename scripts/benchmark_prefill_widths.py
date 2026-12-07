#!/usr/bin/env python3
"""Compare Qwen3.5 ANE W-lane prefill widths with exact-answer checks."""

import contextlib
import argparse
import io
import json
import os
import re
from pathlib import Path

from benchmark_qwen35_4b import run


PROJECT = Path(__file__).resolve().parents[2]
PROMPT_DIR = PROJECT / "benchmarks/context-prompts-20261206-154625"
WIDTHS = (1, 4, 8, 16, 32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "benchmarks/phase3-prefill-widths.json")
    args = parser.parse_args()
    prompt = (PROMPT_DIR / "512.txt").read_text()
    expected = next(row for row in json.loads((PROMPT_DIR / "manifest.json").read_text())
                    if row["target_tokens"] == 512)
    results = []
    for width in WIDTHS:
        print(f"Starting W-lane width {width}", flush=True)
        os.environ["ANE_INT8"] = "1"
        os.environ["ANE_PREFILL_BATCH"] = str(width)
        os.environ["ANE_KV_CACHE_TOKENS"] = "1024"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = run(prompt, 64, 3.0, 64.0, 75.0, 12.0,
                       server=True, requests=1)
        match = re.search(r"Telemetry: (.+)", output.getvalue())
        if not match:
            raise RuntimeError(f"width {width}: no telemetry path: {output.getvalue()[-300:]}")
        telemetry_path = Path(match.group(1))
        telemetry = json.loads(telemetry_path.read_text())
        responses = telemetry.get("request_results") or []
        response = responses[0]["response"] if responses else {}
        observed = re.findall(r"\b[0-9A-F]{10}\b", response.get("text", ""))
        exact = (response.get("ok") is True and
                 response.get("prompt_tokens") == expected["chat_tokens"] and
                 observed == expected["expected_values"])
        row = {"width": width, "telemetry": str(telemetry_path),
               "returncode": code, "exact": exact, "observed_values": observed,
               "expected_values": expected["expected_values"],
               "prompt_tokens": response.get("prompt_tokens"),
               "prefill_tps": response.get("prompt_tps"),
               "prefill_ms": response.get("prefill_ms"),
               "generation_tps": response.get("generation_tps"),
               "headroom_min_gb": telemetry.get("headroom_min_gb"),
               "steady_headroom_gb": telemetry.get("steady_headroom_gb"),
               "paging_peak_mb_s": telemetry.get("paging_peak_mb_s"),
               "steady_swapouts_mb_s": telemetry.get("steady_swapouts_mb_s"),
               "ane_peak_pct": telemetry.get("ane_utilization_peak_pct"),
               "gpu_steady_pct": telemetry.get("steady_gpu_active_pct"),
               "stop_reason": telemetry.get("stop_reason")}
        results.append(row)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Width {width}: exact={exact} prefill={row['prefill_tps']} tok/s "
              f"headroom_min={row['headroom_min_gb']} GB stop={row['stop_reason']}",
              flush=True)
        if code != 0 or not exact:
            raise SystemExit(1)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
