#!/usr/bin/env python3
"""Build deterministic retrieval prompts with measured Qwen chat-token lengths."""

import hashlib
import json
import subprocess
import time
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent
PROJECT = REPO.parent
MODEL = PROJECT / "models/Qwen3.5-4B"
BINARY = REPO / "build/ane.cpp"
TARGETS = (128, 512, 1024, 2048, 4096, 8192)


def value(number):
    return hashlib.sha256(f"ANE-audit-{number:04d}".encode()).hexdigest()[:10].upper()


def prompt(records):
    rows = "\n".join(
        f"K{i:04d} = {value(i)}"
        for i in range(1, records + 1)
    )
    keys = (1, max(1, records // 2), records)
    return ("Audit pairs (values are opaque):\n"
            f"{rows}\n"
            f"Return only the values for K{keys[0]:04d}, K{keys[1]:04d}, K{keys[2]:04d}"
            " in that order, separated by commas.")


def count_chat_tokens(text):
    result = subprocess.run((str(BINARY), "tokenize", "--model", str(MODEL),
                             "--prompt", text), capture_output=True, text=True,
                            check=True, timeout=30)
    return int(result.stdout.strip().splitlines()[-1])


def main():
    output_dir = PROJECT / "benchmarks" / f"context-prompts-{time.strftime('%Y%m%d-%H%M%S')}"
    output_dir.mkdir(parents=True)
    prompts = []
    manifest = []
    for target in TARGETS:
        ceiling = target - 64 if target == 8192 else target
        low, high = 1, 2
        while count_chat_tokens(prompt(high)) <= ceiling:
            low, high = high, high * 2
        while low + 1 < high:
            mid = (low + high) // 2
            if count_chat_tokens(prompt(mid)) <= ceiling:
                low = mid
            else:
                high = mid
        text = prompt(low)
        actual = count_chat_tokens(text)
        keys = (1, max(1, low // 2), low)
        (output_dir / f"{target}.txt").write_text(text)
        prompts.append(text)
        manifest.append({"target_tokens": target, "chat_tokens": actual,
                         "records": low, "keys": [f"K{i:04d}" for i in keys],
                         "expected_values": [value(i) for i in keys]})
        print(f"{target}: {actual} chat tokens, {low} records")
    (output_dir / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(output_dir)


if __name__ == "__main__":
    main()
