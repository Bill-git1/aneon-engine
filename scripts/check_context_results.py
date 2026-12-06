#!/usr/bin/env python3
"""Compare resident Qwen retrieval responses with generated prompt values."""

import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("benchmark", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    results = json.loads(args.benchmark.read_text()).get("request_results", [])
    if len(manifest) != len(results):
        parser.error(f"expected {len(manifest)} responses, got {len(results)}")

    checks = []
    for expected, result in zip(manifest, results):
        response = result["response"]
        observed = re.findall(r"\b[0-9A-F]{10}\b", response.get("text", "").upper())
        values = expected["expected_values"]
        exact = observed == values
        checks.append({"target_tokens": expected["target_tokens"],
                       "chat_tokens": expected["chat_tokens"],
                       "reported_prompt_tokens": response.get("prompt_tokens"),
                       "expected_values": values, "observed_values": observed,
                       "exact": exact, "response_text": response.get("text", "")})
        print(f"{expected['target_tokens']:>4} tokens: "
              f"{'exact' if exact else 'mismatch'}; observed {observed}")
    output = args.benchmark.with_name(args.benchmark.stem + "-quality.json")
    output.write_text(json.dumps(checks, indent=2) + "\n")
    print(f"Saved: {output}")
    raise SystemExit(0 if all(x["exact"] for x in checks) else 1)


if __name__ == "__main__":
    main()
