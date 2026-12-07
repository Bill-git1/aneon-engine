#!/usr/bin/env python3
"""Prepare a prefix, incremental continuation, and full-reprocess control."""

import json
from pathlib import Path

from transformers import AutoTokenizer


PROJECT = Path(__file__).resolve().parents[2]
MODEL = PROJECT / "models/Qwen3.5-4B"
RAW_PROMPT = PROJECT / "benchmarks/context-prompts-20261206-154625/2048.txt"
OUTPUT = PROJECT / "benchmarks/phase3-prefix-cache"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    full = tokenizer.apply_chat_template(
        [{"role": "user", "content": RAW_PROMPT.read_text()}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    choices = []
    for cut, char in enumerate(full):
        if char != "\n":
            continue
        prefix = full[:cut + 1]
        ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        if ids == full_ids[:len(ids)] and 800 <= len(ids) <= 1200:
            choices.append((abs(len(ids) - 1000), prefix, ids))
    if not choices:
        raise RuntimeError("no exact 800–1200 token prefix boundary found")
    _, prefix, ids = min(choices, key=lambda item: item[0])
    requests = [
        {"id": 1, "formatted_prompt": prefix, "max_tokens": 1,
         "return_token_ids": True},
        {"id": 2, "formatted_prompt": full, "max_tokens": 64,
         "return_token_ids": True},
        {"id": 3, "formatted_prompt": full, "max_tokens": 64,
         "return_token_ids": True},
    ]
    (OUTPUT / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")
    (OUTPUT / "manifest.json").write_text(json.dumps({
        "prefix_tokens": len(ids), "full_tokens": len(full_ids),
        "expected_values": ["F21F492C3D", "716DF1E2C3", "BB5463631A"],
        "request_roles": ["cache_prefix", "incremental", "full_reprocess"],
    }, indent=2) + "\n")
    print(f"prefix={len(ids)} full={len(full_ids)} output={OUTPUT}")


if __name__ == "__main__":
    main()
