#!/usr/bin/env python3
"""Prepare an actual two-turn Qwen chat with a fresh reprocessing control."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "benchmarks/phase3-chat-cache"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-size", choices=("512", "2048"), default="512")
    args = parser.parse_args()
    output = OUTPUT if args.prompt_size == "512" else OUTPUT / "2048"
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        PROJECT / "models/Qwen3.5-4B", local_files_only=True)
    first_user = (PROJECT / f"benchmarks/context-prompts-20261206-154625/{args.prompt_size}.txt").read_text()
    second_user = "Now answer only this: what is 7 multiplied by 8?"

    def formatted(messages):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)

    first = formatted([{"role": "user", "content": first_user}])
    second_template = formatted([
        {"role": "user", "content": first_user},
        {"role": "assistant", "content": "__PRIOR_ASSISTANT__"},
        {"role": "user", "content": second_user},
    ])
    boundary = first.rfind("<|im_start|>assistant\n")
    assert boundary > 0
    prefix_ids = tokenizer.encode(first[:boundary], add_special_tokens=False)
    second_ids = tokenizer.encode(second_template, add_special_tokens=False)
    assert second_ids[:len(prefix_ids)] == prefix_ids
    requests = [
        {"id": 1, "formatted_prompt": first, "max_tokens": 32,
         "cache_chat_prefix": True, "return_token_ids": True},
        {"id": 2, "formatted_prompt": second_template,
         "replace_response_from": 1, "max_tokens": 16,
         "cache_chat_prefix": True, "return_token_ids": True},
        {"id": 3, "prompt": "Say ready.", "max_tokens": 1,
         "return_token_ids": True},
        {"id": 4, "formatted_prompt": second_template,
         "replace_response_from": 1, "max_tokens": 16,
         "cache_chat_prefix": True, "return_token_ids": True},
    ]
    (output / "requests-actual.json").write_text(json.dumps(requests, indent=2) + "\n")
    (output / "manifest-actual.json").write_text(json.dumps({
        "first_tokens": len(tokenizer.encode(first, add_special_tokens=False)),
        "shared_tokens": len(prefix_ids), "second_user": second_user,
        "request_roles": ["first_turn", "cached_second_turn", "invalidate",
                          "fresh_second_turn"],
    }, indent=2) + "\n")
    print(f"first={len(tokenizer.encode(first, add_special_tokens=False))} "
          f"shared={len(prefix_ids)} output={output}")


if __name__ == "__main__":
    main()
