#!/usr/bin/env python3
"""Compare a monitored resident audit sweep with its expected opaque values."""

import argparse
import json
import re
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT / "benchmarks/context-prompts-20261206-154625/manifest.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = json.loads(args.telemetry.read_text())
    expected = json.loads(args.manifest.read_text())
    requests = run.get("request_results") or []
    if len(requests) != len(expected):
        raise SystemExit(f"expected {len(expected)} requests, found {len(requests)}")
    rows = []
    for target, observed in zip(expected, requests):
        response = observed["response"]
        values = re.findall(r"\b[0-9A-F]{10}\b", response.get("text", ""))
        rows.append({"target_tokens": target["target_tokens"],
                     "expected_chat_tokens": target["chat_tokens"],
                     "reported_prompt_tokens": response.get("prompt_tokens"),
                     "expected_values": target["expected_values"],
                     "observed_values": values,
                     "exact": response.get("ok") is True and
                              response.get("prompt_tokens") == target["chat_tokens"] and
                              values == target["expected_values"],
                     "response_text": response.get("text"),
                     "prefill_tps": response.get("prompt_tps"),
                     "generation_tps": response.get("generation_tps")})
    report = {"telemetry": str(args.telemetry), "all_exact": all(r["exact"] for r in rows),
              "rows": rows}
    payload = json.dumps(report, indent=2) + "\n"
    output = args.output or args.telemetry.with_name(args.telemetry.stem + "-quality.json")
    output.write_text(payload)
    print(payload, end="")
    raise SystemExit(0 if report["all_exact"] else 1)


if __name__ == "__main__":
    main()
