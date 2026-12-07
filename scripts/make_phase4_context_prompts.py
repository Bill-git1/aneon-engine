#!/usr/bin/env python3
"""Generate deterministic exact-value probes below configured context limits."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from transformers import AutoTokenizer


PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT / "ane.cpp"
MODEL = PROJECT / "models/Qwen3.5-4B"
OUTPUT = PROJECT / "benchmarks/phase4-context-prompts"
VARIANTS = (("early", 301, (0.02, 0.48, 0.87)),
            ("late", 302, (0.13, 0.59, 0.97)))


def value(seed, number):
    return hashlib.sha256(f"ANE-phase4-{seed}-{number:04d}".encode()).hexdigest()[:10].upper()


def make_prompt(seed, records, positions):
    keys = tuple(max(1, min(records, round(records * p))) for p in positions)
    rows = "\n".join(f"K{i:04d} = {value(seed, i)}" for i in range(1, records + 1))
    prompt = ("Ledger of exact opaque identifiers:\n" + rows + "\n"
              f"Copy only the values for K{keys[0]:04d}, K{keys[1]:04d}, "
              f"K{keys[2]:04d} in that order, separated by commas.")
    return prompt, keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", default="12000,16000,24000,32000")
    args = parser.parse_args()
    targets = [int(item) for item in args.targets.split(",")]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    manifest = []
    for target in targets:
        if target < 128 or target > 32000:
            parser.error("targets must be between 128 and 32000")
        length_limit = target - 96  # reserve generation and next-turn space
        for name, seed, positions in VARIANTS:
            def formatted_ids(records):
                prompt, _ = make_prompt(seed, records, positions)
                return tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False)["input_ids"]

            low, high = 1, max(2, target // 18)
            while len(formatted_ids(high)) <= length_limit:
                low, high = high, high * 2
            while low + 1 < high:
                middle = (low + high) // 2
                if len(formatted_ids(middle)) <= length_limit:
                    low = middle
                else:
                    high = middle
            prompt, keys = make_prompt(seed, low, positions)
            official_ids = formatted_ids(low)
            proc = subprocess.run([
                str(REPO / "build/ane.cpp"), "tokenize", "--model", str(MODEL),
                "--prompt", prompt, "--token-ids"],
                capture_output=True, text=True, check=True, timeout=60)
            native_ids = json.loads(proc.stdout.strip().splitlines()[-1])
            if native_ids != official_ids:
                raise RuntimeError(f"native/official tokenizer mismatch at {target}/{name}")
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            directory = OUTPUT / str(target)
            directory.mkdir(exist_ok=True)
            raw = directory / f"{name}.txt"
            reference = directory / f"{name}.reference.txt"
            raw.write_text(prompt)
            reference.write_text(rendered + "\n")
            item = {"target": target, "name": name, "seed": seed,
                    "records": low, "chat_tokens": len(native_ids),
                    "raw_prompt": str(raw), "reference_prompt": str(reference),
                    "keys": [f"K{i:04d}" for i in keys],
                    "expected_values": [value(seed, i) for i in keys]}
            manifest.append(item)
            print(target, name, len(native_ids), low, flush=True)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
