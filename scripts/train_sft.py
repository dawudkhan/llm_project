import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
from pathlib import Path

import bitsandbytes as bnb
import torch
from datasets import load_dataset
from peft import LoraConfig
from pause import PAUSED_EXIT, PauseCallback, last_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
STOP_IDS = [151645, 151643]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=["full", "lora"], default="full")
    parser.add_argument("--data", default="data/sft")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out, if any")
    args = parser.parse_args()

    lr = args.lr or (1e-5 if args.mode == "full" else 2e-4)
    out = Path(args.out)
    data = load_dataset("json", data_files={"train": f"{args.data}/train.jsonl", "val": f"{args.data}/val.jsonl"})
    data = data.remove_columns(["source", "lang"])

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float32 if args.mode == "full" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    peft_config = None
    if args.mode == "lora":
        peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")

    optimizer = None
    if args.mode == "full":
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)

    config = SFTConfig(
        output_dir=str(out),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        max_length=args.max_length,
        completion_only_loss=True,
        eos_token="<|im_end|>",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=300,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
    )
    pause = PauseCallback()
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=data["train"],
        eval_dataset=data["val"],
        processing_class=tokenizer,
        peft_config=peft_config,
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

    model = trainer.model
    if args.mode == "lora":
        model = model.merge_and_unload()
    model.generation_config.eos_token_id = STOP_IDS
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.to(torch.bfloat16).save_pretrained(out / "final")
    tokenizer.save_pretrained(out / "final")

    peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    run = {**vars(args), "lr": lr, "peak_gb": peak_gb, "log": trainer.state.log_history}
    (out / "run.json").write_text(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
