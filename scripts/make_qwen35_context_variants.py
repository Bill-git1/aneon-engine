#!/usr/bin/env python3
"""Make seeded 8K retrieval prompts with varied needle positions."""

import hashlib
import json
import subprocess
from pathlib import Path

from transformers import AutoTokenizer


PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT / "ane.cpp"
MODEL = PROJECT / "models/Qwen3.5-4B"
OUTPUT = PROJECT / "benchmarks/phase3-context-variants"
TARGET = 8000
VARIANTS = (("early", 101, (0.02, 0.24, 0.76)),
            ("late", 202, (0.10, 0.51, 0.96)))


def value(seed, number):
    return hashlib.sha256(f"ANE-phase3-{seed}-{number:04d}".encode()).hexdigest()[:10].upper()


def make_prompt(seed, records, positions):
    keys = tuple(max(1, min(records, round(records * p))) for p in positions)
    rows = "\n".join(f"K{i:04d} = {value(seed, i)}" for i in range(1, records + 1))
    prompt = ("Ledger of exact opaque identifiers:\n" + rows + "\n"
              f"Copy only the values for K{keys[0]:04d}, K{keys[1]:04d}, "
              f"K{keys[2]:04d} in that order, separated by commas.")
    return prompt, keys


def native_ids(prompt):
    result = subprocess.run(
        [str(REPO / "build/ane.cpp"), "tokenize", "--model", str(MODEL),
         "--prompt", prompt, "--token-ids"],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    manifest = []
    prompts = []
    for name, seed, positions in VARIANTS:
        low, high = 1, 2
        while len(native_ids(make_prompt(seed, high, positions)[0])) <= TARGET:
            low, high = high, high * 2
        while low + 1 < high:
            mid = (low + high) // 2
            if len(native_ids(make_prompt(seed, mid, positions)[0])) <= TARGET:
                low = mid
            else:
                high = mid
        prompt, keys = make_prompt(seed, low, positions)
        native = native_ids(prompt)
        messages = [{"role": "user", "content": prompt}]
        options = {"add_generation_prompt": True, "enable_thinking": False}
        official = tokenizer.apply_chat_template(messages, tokenize=True, **options)["input_ids"]
        if native != official:
            raise RuntimeError(f"native/official token mismatch for {name}")
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, **options)
        raw_path = OUTPUT / f"{name}.txt"
        reference_path = OUTPUT / f"{name}.reference.txt"
        raw_path.write_text(prompt)
        # llama-completion --file removes one final newline.
        reference_path.write_text(rendered + "\n")
        prompts.append(prompt)
        manifest.append({"name": name, "seed": seed, "records": low,
                         "chat_tokens": len(native), "raw_prompt": str(raw_path),
                         "reference_prompt": str(reference_path),
                         "keys": [f"K{i:04d}" for i in keys],
                         "expected_values": [value(seed, i) for i in keys]})
        print(name, len(native), low, keys, flush=True)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUTPUT / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
