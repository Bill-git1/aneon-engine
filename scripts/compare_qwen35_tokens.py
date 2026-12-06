#!/usr/bin/env python3
"""Check that native and official Qwen token IDs match for saved prompts."""

import argparse
import json
import subprocess
from pathlib import Path

from transformers import AutoTokenizer


PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT / "ane.cpp"
MODEL = PROJECT / "models/Qwen3.5-4B"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    results = []
    for path in sorted(args.prompt_dir.glob("[0-9]*.txt"), key=lambda p: int(p.stem)):
        prompt = path.read_text()
        official = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        )["input_ids"]
        native = subprocess.run(
            [str(REPO / "build/ane.cpp"), "tokenize", "--model", str(MODEL),
             "--prompt", prompt, "--token-ids"],
            capture_output=True, text=True, check=True, timeout=30,
        )
        actual = json.loads(native.stdout.strip().splitlines()[-1])
        mismatch = next((i for i, pair in enumerate(zip(official, actual))
                         if pair[0] != pair[1]), None)
        results.append({"prompt": path.name, "official_count": len(official),
                        "native_count": len(actual), "exact_match": official == actual,
                        "first_mismatch": mismatch})
    report = {"model": str(MODEL), "prompt_dir": str(args.prompt_dir),
              "results": results, "all_match": all(x["exact_match"] for x in results)}
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end="")
    raise SystemExit(0 if report["all_match"] else 1)


if __name__ == "__main__":
    main()
