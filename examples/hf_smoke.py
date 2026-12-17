"""First end-to-end HF experiment; an exact decode is not guaranteed."""
import argparse
import time

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessorList,
    set_seed,
)

from arcmark_reproduction import ArcMark, ArcMarkConfig
from arcmark_reproduction.hf import ArcMarkLogitsProcessor
from arcmark_reproduction.side_info import generate_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilgpt2")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--message", default="A")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="The history of scientific discovery")
    args = parser.parse_args()
    set_seed(args.seed)

    k = len(args.message.encode("utf-8")) * 8
    if not 0 < k <= 16:
        parser.error("Use a 1- or 2-byte message for this smoke test.")
    config = ArcMarkConfig(
        message_bits=k, p=2**k, r=64, phi=0.0,
        context_width=3, device="cpu", decoder_batch_size=4096,
    )
    arcmark = ArcMark(config, generate_key(args.seed))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model = model.to(args.device).eval()
    processor = ArcMarkLogitsProcessor(arcmark, tokenizer, args.message, top_k=50)
    inputs = tokenizer(args.prompt, return_tensors="pt").to(args.device)
    prompt_ids = inputs["input_ids"][0].tolist()
    # Fresh sampling configuration: no post-watermark filtering or reweighting.
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    generation_config = GenerationConfig(
        do_sample=True, num_beams=1, num_return_sequences=1,
        temperature=1.0, top_k=0, top_p=1.0,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=model.generation_config.eos_token_id,
        bos_token_id=model.generation_config.bos_token_id,
        pad_token_id=pad,
    )

    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs, generation_config=generation_config,
            logits_processor=LogitsProcessorList([processor]),
        )
    generation_seconds = time.perf_counter() - t0
    generated_ids = output[0, len(prompt_ids):].tolist()
    t0 = time.perf_counter()
    recovered, score = processor.decode(generated_ids, prompt_ids=prompt_ids)
    decode_seconds = time.perf_counter() - t0
    expected = arcmark.prepare_message(args.message)
    print(tokenizer.decode(generated_ids, skip_special_tokens=True))
    print(f"Generated tokens: {len(generated_ids)}")
    print(f"Expected bits:    {expected.tolist()}")
    print(f"Recovered bits:   {recovered.tolist()}")
    print(f"Recovered bytes:  {np.packbits(recovered).tobytes()!r}")
    print(f"Exact recovery:   {np.array_equal(expected, recovered)}")
    print(f"Angular score:    {score:.6f}")
    print(f"Generation: {generation_seconds:.2f}s; decoding: {decode_seconds:.2f}s")


if __name__ == "__main__":
    main()