#!/usr/bin/env python3
"""Deterministic, text-only CPU reference using the original Qwen3.5-4B shards.

The text model is constructed on the meta device and assigned mmap-backed
checkpoint tensors. This avoids loading the unused vision tower and duplicate
copies of the 4B text weights. No Metal/MPS device is used.
"""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM, Qwen3_5TextRotaryEmbedding,
)


PROJECT = Path(__file__).resolve().parents[2]
MODEL = PROJECT / "models/Qwen3.5-4B"


def rss_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3, 3)


def load_model():
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True).text_config
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)

    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    text_keys = {key.removeprefix("model.language_model."): shard
                 for key, shard in index.items() if key.startswith("model.language_model.")}
    state = {}
    for shard in sorted(set(text_keys.values())):
        with safe_open(MODEL / shard, framework="pt", device="cpu") as handle:
            for key, location in text_keys.items():
                if location == shard:
                    state["model." + key] = handle.get_tensor("model.language_model." + key)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing != ["lm_head.weight"] or unexpected:
        raise RuntimeError(f"checkpoint mapping mismatch: missing={missing}, unexpected={unexpected}")
    model.tie_weights()
    # Non-persistent RoPE buffers are absent from the checkpoint/state_dict.
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise RuntimeError("tied lm_head is not shared with embeddings")
    model.eval()
    return model


def run_prompt(model, tokenizer, prompt, max_new_tokens, chunk_size):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False,
    )["input_ids"]
    cache = None
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(ids), chunk_size):
            chunk = torch.tensor([ids[start:start + chunk_size]], dtype=torch.long)
            output = model(input_ids=chunk, cache=cache, use_cache=True, logits_to_keep=1)
            cache = output.cache
            if (start + chunk_size) % 128 < chunk_size or start + chunk_size >= len(ids):
                print(json.dumps({"stage": "prefill", "tokens": min(start + chunk_size, len(ids)),
                                  "elapsed_s": round(time.monotonic() - started, 2),
                                  "rss_gb": rss_gb()}), flush=True)
        prefill_s = time.monotonic() - started
        generated = []
        top_values, top_ids = torch.topk(output.logits[0, -1].float(), 5)
        initial_top = [{"id": int(i), "logit": round(float(v), 5)}
                       for v, i in zip(top_values, top_ids)]
        for _ in range(max_new_tokens):
            next_id = int(output.logits[0, -1].argmax())
            generated.append(next_id)
            if next_id == tokenizer.eos_token_id:
                break
            output = model(input_ids=torch.tensor([[next_id]]), cache=cache,
                           use_cache=True, logits_to_keep=1)
            cache = output.cache
    return {"prompt_tokens": len(ids), "prefill_s": round(prefill_s, 2),
            "total_s": round(time.monotonic() - started, 2), "rss_gb": rss_gb(),
            "first_top_logits": initial_top, "generated_ids": generated,
            "generated_text": tokenizer.decode(generated, skip_special_tokens=True)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompts", nargs="+", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if torch.backends.mps.is_available():
        raise RuntimeError("CPU reference requires MPS unavailable/disabled")
    start = time.monotonic()
    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    print(json.dumps({"stage": "loaded", "elapsed_s": round(time.monotonic() - start, 2),
                      "rss_gb": rss_gb(), "device": "cpu", "dtype": str(model.dtype),
                      "threads": args.threads}), flush=True)
    results = []
    for prompt_path in args.prompts:
        result = run_prompt(model, tokenizer, prompt_path.read_text(),
                            args.max_new_tokens, args.chunk_size)
        result["prompt"] = str(prompt_path)
        results.append(result)
        print(json.dumps({"stage": "result", **result}), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
