import argparse
import time

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(mode, model_path):
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    if mode == "lora":
        model.enable_input_require_grads()
        config = LoraConfig(r=16, lora_alpha=32, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
        params = [p for p in model.parameters() if p.requires_grad]
        return model, torch.optim.AdamW(params, lr=1e-4)

    return model, bnb.optim.AdamW8bit(model.parameters(), lr=1e-5)


def bench(mode, args):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, opt = load(mode, args.model)
    x = torch.randint(0, model.config.vocab_size, (args.batch, args.seq), device="cuda")

    def step():
        model(input_ids=x, labels=x).loss.backward()
        opt.step()
        opt.zero_grad()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize()

    tokens_per_sec = args.steps * args.batch * args.seq / (time.time() - start)
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    hours = 15e6 / tokens_per_sec / 3600
    print(f"{mode}: {round(tokens_per_sec)} tok/s, peak {round(peak_gb, 2)} gb, 15m tokens in {round(hours, 1)} h")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen2.5-0.5B")
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--modes", default="lora,full")
    args = parser.parse_args()

    print(f"gpu: {torch.cuda.get_device_name().lower()}, seq {args.seq}, batch {args.batch}")
    for mode in args.modes.split(","):
        try:
            bench(mode, args)
        except torch.cuda.OutOfMemoryError:
            print(f"{mode}: out of memory")


if __name__ == "__main__":
    main()
