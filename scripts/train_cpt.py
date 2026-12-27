import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from pause import PAUSED_EXIT, PauseCallback, last_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class Chunks(Dataset):
    def __init__(self, array):
        self.array = array

    def __len__(self):
        return len(self.array)

    def __getitem__(self, i):
        ids = torch.from_numpy(self.array[i].astype(np.int64))
        return {"input_ids": ids, "labels": ids}


def build_mix(data, urdu_frac, tokens, seed):
    urdu = np.load(data / "urdu_train.npy", mmap_mode="r")
    english = np.load(data / "english_train.npy", mmap_mode="r")
    rows = tokens // urdu.shape[1]
    n_urdu = round(rows * urdu_frac)
    n_english = rows - n_urdu
    if n_urdu > len(urdu) or n_english > len(english):
        raise SystemExit(f"not enough data: need {n_urdu} urdu and {n_english} english rows")
    mix = np.concatenate([urdu[:n_urdu], english[:n_english]])
    np.random.default_rng(seed).shuffle(mix)
    print(f"mix: {n_urdu} urdu rows, {n_english} english rows, {mix.size} tokens")
    return mix


def load_model(args):
    if args.mode == "full":
        return AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.enable_input_require_grads()
    config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdu-frac", type=float, required=True)
    parser.add_argument("--mode", choices=["full", "lora"], default="full")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="models/Qwen2.5-0.5B")
    parser.add_argument("--data", default="data/cpt")
    parser.add_argument("--tokens", type=int, default=15_000_000)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--eval-rows", type=int, default=128)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out, if any")
    args = parser.parse_args()

    lr = args.lr or (2e-5 if args.mode == "full" else 2e-4)
    data = Path(args.data)
    out = Path(args.out)

    train = Chunks(build_mix(data, args.urdu_frac, args.tokens, args.seed))
    evals = {
        "urdu": Chunks(np.load(data / "urdu_val.npy")[:args.eval_rows]),
        "english": Chunks(np.load(data / "english_val.npy")[:args.eval_rows]),
    }

    model = load_model(args)
    model.config.use_cache = False

    training_args = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=1,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
    )
    optimizer = None
    if args.mode == "full":
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
    pause = PauseCallback()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=evals,
        optimizers=(optimizer, None),
        callbacks=[pause],
    )
    resume = last_checkpoint(out) if args.resume else None
    if not resume:
        trainer.evaluate()
    trainer.train(resume_from_checkpoint=resume)
    if pause.paused:
        print(f"paused at step {trainer.state.global_step}")
        sys.exit(PAUSED_EXIT)

    if args.mode == "lora":
        model = model.merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(out / "final")
    AutoTokenizer.from_pretrained(args.model).save_pretrained(out / "final")

    peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    run = {**vars(args), "lr": lr, "peak_gb": peak_gb, "log": trainer.state.log_history}
    (out / "run.json").write_text(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
