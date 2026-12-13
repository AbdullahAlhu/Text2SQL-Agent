"""Check GPU memory and response time with PyTorch limited to a given amount of memory.

  python check_vram.py --limit-gb 8      # RTX 2070 class
  python check_vram.py --limit-gb 4      # GTX 1650 class
  python check_vram.py --limit-gb 8 --fp16
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import torch

from inference import Text2SQLModel, answer_question
from text2sql_core import discover_schema

QUESTIONS = [
    "How many employees are in each department?",
    "كم عدد المشاريع في كل إدارة؟",
    "Who are the five most recently hired employees?",
    "ما متوسط ساعات العمل المخصصة لكل مشروع؟",
    "Which employees earn more than their manager?",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-gb", type=float, required=True)
    parser.add_argument("--adapter", default="models/phase04_qlora_v2/final_adapter")
    parser.add_argument("--fp16", action="store_true", help="load fp16 weights instead of 4-bit")
    parser.add_argument("--beams", type=int, default=4)
    args = parser.parse_args()

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.limit_gb * 1024**3 / total), 0)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = Text2SQLModel(adapter_dir=args.adapter, four_bit=not args.fp16)
    load_seconds = time.perf_counter() - t0
    after_load = torch.cuda.max_memory_allocated() / 1024**3

    src = sqlite3.connect("databases/hr_demo.sqlite")
    conn = sqlite3.connect(":memory:")
    src.backup(conn)
    src.close()
    schema = discover_schema(conn)
    runs = []
    for q in QUESTIONS:
        ans = answer_question(model, conn, schema, q, k=args.beams)
        runs.append({"question": q, "status": ans.status, "sql": ans.sql, "seconds": round(ans.latency_seconds, 2)})
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "memory_cap_gb": args.limit_gb,
        "weights": "fp16" if args.fp16 else "4-bit NF4 (bitsandbytes)",
        "beams": args.beams,
        "load_seconds": round(load_seconds, 1),
        "peak_gb_after_load": round(after_load, 2),
        "peak_gb_during_requests": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "mean_seconds_per_request": round(sum(r["seconds"] for r in runs) / len(runs), 2),
        "requests": runs,
    }
    out = Path("outputs/runtime")
    out.mkdir(parents=True, exist_ok=True)
    name = f"vram_check_{int(args.limit_gb)}gb_{'fp16' if args.fp16 else '4bit'}.json"
    (out / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
