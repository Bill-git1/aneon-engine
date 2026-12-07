#!/usr/bin/env python3
"""Verify resident incremental prefill against full prompt reprocessing."""

import argparse
import json
import re
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT / "benchmarks/phase3-prefix-cache/manifest.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = json.loads(args.telemetry.read_text())
    manifest = json.loads(args.manifest.read_text())
    requests = run.get("request_results") or []
    if len(requests) != 3:
        raise SystemExit(f"expected 3 responses, got {len(requests)}")
    first, incremental, full = (item["response"] for item in requests)
    values = re.findall(r"\b[0-9A-F]{10}\b", incremental.get("text", ""))
    checks = {
        "first_prefix_filled": first.get("prompt_tokens") == manifest["prefix_tokens"] and
                               first.get("reused_prompt_tokens") == 0,
        "incremental_reused_prefix":
            incremental.get("prompt_tokens") == manifest["full_tokens"] and
            incremental.get("reused_prompt_tokens") == manifest["prefix_tokens"] and
            incremental.get("prefill_tokens") == manifest["full_tokens"] - manifest["prefix_tokens"],
        "control_reset": full.get("prompt_tokens") == manifest["full_tokens"] and
                         full.get("reused_prompt_tokens") == 0 and
                         full.get("prefill_tokens") == manifest["full_tokens"],
        "generated_ids_equal": incremental.get("generated_token_ids") ==
                               full.get("generated_token_ids"),
        "answer_exact": values == manifest["expected_values"],
        "clean_exit": run.get("returncode") == 0 and run.get("stop_reason") is None,
    }
    report = {"telemetry": str(args.telemetry), "checks": checks,
              "all_passed": all(checks.values()),
              "incremental_prefill_ms": incremental.get("prefill_ms"),
              "full_prefill_ms": full.get("prefill_ms"),
              "prefill_speedup": (full["prefill_ms"] / incremental["prefill_ms"]
                                  if incremental.get("prefill_ms") else None)}
    payload = json.dumps(report, indent=2) + "\n"
    output = args.output or args.telemetry.with_name(args.telemetry.stem + "-prefix-quality.json")
    output.write_text(payload)
    print(payload, end="")
    raise SystemExit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
