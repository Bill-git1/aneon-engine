#!/usr/bin/env python3
"""Render saved audit prompts with the official deterministic Qwen chat template."""

import json
from pathlib import Path

from transformers import AutoTokenizer


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "benchmarks/context-prompts-20261206-154625"
DEST = PROJECT / "benchmarks/phase3-reference-prompts"
MODEL = PROJECT / "models/Qwen3.5-4B"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    manifest = []
    for path in sorted(SOURCE.glob("[0-9]*.txt"), key=lambda p: int(p.stem)):
        messages = [{"role": "user", "content": path.read_text()}]
        options = {"add_generation_prompt": True, "enable_thinking": False}
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, **options)
        ids = tokenizer.apply_chat_template(messages, tokenize=True, **options)["input_ids"]
        # llama-completion's --file option removes one final newline. Supply
        # one extra so its effective prompt matches the official token IDs.
        (DEST / path.name).write_text(rendered + "\n")
        manifest.append({"prompt": path.name, "token_count": len(ids), "token_ids": ids})
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()
