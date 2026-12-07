#!/usr/bin/env python3
"""Check deterministic extended-context retrieval against its manifest."""

import argparse
import json
import re
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--manifest", type=Path,
                        default=PROJECT / "benchmarks/phase4-context-prompts/manifest.json")
    args = parser.parse_args()
    run = json.loads(args.telemetry.read_text())
    manifest = [entry for entry in json.loads(args.manifest.read_text())
                if entry["target"] == args.target]
    requests = run.get("request_results") or []
    if len(requests) != len(manifest):
        raise SystemExit(f"expected {len(manifest)} results, got {len(requests)}")
    rows = []
    for expected, result in zip(manifest, requests):
        response = result["response"]
        observed = re.findall(r"\b[0-9A-F]{10}\b", response.get("text", ""))
        rows.append({"name": expected["name"], "seed": expected["seed"],
                     "chat_tokens": expected["chat_tokens"],
                     "reported_prompt_tokens": response.get("prompt_tokens"),
                     "expected_values": expected["expected_values"],
                     "observed_values": observed,
                     "exact": response.get("ok") is True and
                              response.get("prompt_tokens") == expected["chat_tokens"] and
                              observed == expected["expected_values"],
                     "prefill_tps": response.get("prompt_tps"),
                     "generation_tps": response.get("generation_tps")})
    report = {"telemetry": str(args.telemetry), "target": args.target,
              "all_exact": all(row["exact"] for row in rows),
              "clean_exit": run.get("returncode") == 0 and run.get("stop_reason") is None,
              "rows": rows}
    report["passed"] = report["all_exact"] and report["clean_exit"]
    output = args.telemetry.with_name(args.telemetry.stem + "-phase4-quality.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
