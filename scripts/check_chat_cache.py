#!/usr/bin/env python3
"""Check that chat-turn checkpoint reuse matches full reprocessing exactly."""

import argparse
import json
import re
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--manifest", type=Path,
                        default=PROJECT / "benchmarks/phase3-chat-cache/manifest-actual.json")
    args = parser.parse_args()
    run = json.loads(args.telemetry.read_text())
    manifest = json.loads(args.manifest.read_text())
    items = run.get("request_results") or []
    if len(items) != 4:
        raise SystemExit(f"expected four responses, got {len(items)}")
    first, cached, invalidate, fresh = (item["response"] for item in items)
    checks = {
        "all_requests_succeeded": all(item.get("ok") for item in
                                       (first, cached, invalidate, fresh)),
        "first_turn_has_answer": bool(first.get("text")),
        "first_values_exact": (re.findall(r"\b[0-9A-F]{10}\b", first.get("text", "")) ==
                               manifest["expected_first_values"] if
                               manifest.get("expected_first_values") else True),
        "chat_prefix_reused": cached.get("reused_prompt_tokens") == manifest["shared_tokens"] and
                              cached.get("prefill_tokens", 0) > 0,
        "unrelated_request_invalidated": invalidate.get("reused_prompt_tokens") == 0,
        "control_reprocessed": fresh.get("reused_prompt_tokens") == 0 and
                               fresh.get("prompt_tokens") == cached.get("prompt_tokens"),
        "generated_ids_equal": cached.get("generated_token_ids") ==
                               fresh.get("generated_token_ids"),
        "answer_correct": cached.get("text", "").strip() == "56",
        "clean_exit": run.get("returncode") == 0 and run.get("stop_reason") is None,
    }
    report = {"telemetry": str(args.telemetry), "checks": checks,
              "all_passed": all(checks.values()),
              "first_answer": first.get("text"),
              "cached_prefill_ms": cached.get("prefill_ms"),
              "fresh_prefill_ms": fresh.get("prefill_ms"),
              "prefill_speedup": fresh["prefill_ms"] / cached["prefill_ms"]
              if cached.get("prefill_ms") else None}
    output = args.telemetry.with_name(args.telemetry.stem + "-chat-cache-quality.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
