"""Train QLoRA adapter v2 on Qwen2.5-1.5B-Instruct.

Data: our synthetic set + 4,000 rows sampled from sql-create-context.
The loss is computed on the SQL answer only. One checkpoint is saved per
epoch; we pick between them with evaluate_system.py on the validation set.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from text2sql_core import build_prompt


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def to_prompt_completion(row: dict) -> dict:
    return {
        "prompt": build_prompt(row["question"], row["context"]),
        "completion": [{"role": "assistant", "content": row["answer"].strip()}],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--source-sample", type=int, default=4000,
                        help="rows sampled from sql-create-context train split")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--output", default="models/phase04_qlora_v2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    synthetic = read_jsonl(project / "data/synthetic/synthetic_train.jsonl")
    source = read_jsonl(project / "data/processed/source_splits/train.jsonl")
    source_sample = rng.sample(source, args.source_sample)
    rows = synthetic + source_sample
    rng.shuffle(rows)
    # small slice of the validation schemas, only for the eval loss
    val_rows = read_jsonl(project / "data/synthetic/synthetic_validation.jsonl")[:128]
    train_ds = Dataset.from_list([to_prompt_completion(r) for r in rows])
    eval_ds = Dataset.from_list([to_prompt_completion(r) for r in val_rows])

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=quant,
                                                 device_map={"": 0}, dtype=torch.bfloat16, use_kernels=False)
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    config = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        bf16=True,
        max_length=1024,
        gradient_checkpointing=True,
        completion_only_loss=True,
        report_to="none",
        seed=args.seed,
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=train_ds, eval_dataset=eval_ds,
                         processing_class=tokenizer, peft_config=lora)
    trainer.model.print_trainable_parameters()
    started = time.time()
    result = trainer.train()
    elapsed = time.time() - started
    trainer.save_model(str(out_dir / "final_adapter"))
    tokenizer.save_pretrained(str(out_dir / "final_adapter"))
    metrics = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": args.base_model,
        "method": "QLoRA 4-bit NF4, bf16 compute",
        "gpu": torch.cuda.get_device_name(0),
        "train_examples": len(rows),
        "train_examples_synthetic": len(synthetic),
        "train_examples_sql_create_context": len(source_sample),
        "loss_eval_examples_synthetic_validation": len(val_rows),
        "epochs": args.epochs,
        "lora": {"r": args.rank, "alpha": 2 * args.rank, "dropout": 0.05, "target_modules": lora.target_modules and sorted(lora.target_modules)},
        "learning_rate": args.lr,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "train_runtime_seconds": round(elapsed, 1),
        "train_loss": result.training_loss,
        "log_history": trainer.state.log_history,
        "golden_test_touched": False,
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "log_history"}, indent=2))


if __name__ == "__main__":
    main()
