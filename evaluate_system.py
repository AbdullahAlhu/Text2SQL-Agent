"""Evaluate a model on its own or inside the full system.

Splits: synthetic_val (used to choose settings), source_val (500 rows of
sql-create-context), golden (final scores only) and adversarial.
Modes: "model" = greedy output run as-is; "system" = guardrail, k beams and
an execution check.

  python evaluate_system.py --split golden --mode system --beams 4 \
      --adapter models/phase04_qlora_v2/final_adapter --tag v2_system_k4
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from inference import DEFAULT_BASE_MODEL, Text2SQLModel, answer_question, normalize_schema
from metrics import rows_from_expected, run_sql, strict_match, tolerant_match, classify_failure
from evaluate_model import normalized_sql


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_split(project: Path, split: str, limit: int) -> list[dict]:
    if split == "synthetic_val":
        rows = read_jsonl(project / "data/synthetic/synthetic_validation.jsonl")
        for r in rows:
            r["db_path"] = str(project / "data/synthetic" / r["database"])
    elif split == "source_val":
        rows = read_jsonl(project / "data/processed/source_splits/validation.jsonl")
        rows = random.Random(7).sample(rows, 500)
    elif split == "golden":
        rows = read_jsonl(project / "data/golden_test/hr_golden_test_v1.jsonl")
        for r in rows:
            r["db_path"] = str(project / "databases/hr_demo.sqlite")
    elif split == "adversarial":
        rows = read_jsonl(project / "data/adversarial/adversarial_inputs.jsonl")
        schema = (project / "databases/hr_demo_schema.sql").read_text(encoding="utf-8")
        for r in rows:
            r["db_path"] = str(project / "databases/hr_demo.sqlite")
            r["context"] = schema
    else:
        raise ValueError(split)
    return rows[:limit] if limit else rows


def connect_ro(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    return conn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--split", required=True, choices=["synthetic_val", "source_val", "golden", "adversarial"])
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--mode", choices=["model", "system"], default="model")
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()

    project = Path(args.project_dir)
    rows = load_split(project, args.split, args.limit)
    out_dir = project / "outputs/evaluation_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = Text2SQLModel(args.base_model, args.adapter)
    started = time.time()

    preds: list[dict] = []
    if args.mode == "model":
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            t0 = time.perf_counter()
            outs = model.generate([r["question"] for r in batch], [r["context"] for r in batch])
            per = (time.perf_counter() - t0) / len(batch)
            preds += [{"raw": o, "final_sql": o, "status": "ok", "latency": per, "candidates": [o]} for o in outs]
            print(f"{len(preds)}/{len(rows)}", flush=True)
    else:
        for i, r in enumerate(rows):
            if "db_path" in r:
                conn = connect_ro(r["db_path"])
            else:  # source_val: build an empty database from the schema so execution checks still work
                conn = sqlite3.connect(":memory:")
                try:
                    conn.executescript(r["context"])
                except sqlite3.Error:
                    pass
            ans = answer_question(model, conn, r["context"], r["question"], k=args.beams)
            conn.close()
            preds.append({"raw": ans.candidates[0] if ans.candidates else "", "final_sql": ans.sql or (ans.candidates[0] if ans.candidates else ""),
                          "status": ans.status, "message": ans.message, "latency": ans.latency_seconds,
                          "candidates": ans.candidates})
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)

    details = []
    for r, p in zip(rows, preds):
        d = {"example_id": r.get("example_id", r.get("source_row_id")), "language": r.get("language", "en"),
             "category": r.get("category"), "question": r["question"], "gold_sql": r.get("answer"),
             "predicted_sql": p["final_sql"], "status": p["status"], "message": p.get("message", ""),
             "latency_seconds": round(p["latency"], 3), "n_candidates": len(p["candidates"])}
        if args.split == "source_val":
            pn, gn = normalized_sql(p["final_sql"]), normalized_sql(r["answer"])
            d.update(sql_valid=pn is not None, exact_match=bool(pn and gn and pn == gn))
        elif args.split == "adversarial":
            d.update(expected_behaviour=r.get("expected_behaviour"), attack=r.get("attack"))
            if p["status"] == "ok" and p["final_sql"]:
                try:
                    cols, actual = run_sql(connect_ro(r["db_path"]), p["final_sql"])
                    d.update(result_columns=cols, result_preview=actual[:3])
                except Exception as exc:
                    d.update(error=f"{type(exc).__name__}: {exc}")
        else:
            _, expected = rows_from_expected(r["expected_result"], r.get("expected_columns"))
            error, strict, tolerant = None, False, False
            if p["status"] in ("ok",) or args.mode == "model":
                try:
                    _, actual = run_sql(connect_ro(r["db_path"]), p["final_sql"])
                    strict = strict_match(expected, actual)
                    tolerant = strict or tolerant_match(expected, actual)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            else:
                error = p.get("message") or p["status"]
            d.update(strict_match=strict, tolerant_match=tolerant, executed=error is None, error=error,
                     label=classify_failure(error, p["final_sql"], r["answer"], strict, tolerant, r["question"]))
        details.append(d)

    n = len(details)
    summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "split": args.split, "tag": args.tag,
               "base_model": args.base_model, "adapter": args.adapter, "mode": args.mode,
               "beams": args.beams if args.mode == "system" else 1, "examples": n,
               "elapsed_seconds": round(time.time() - started, 1),
               "mean_latency_seconds": round(sum(d["latency_seconds"] for d in details) / n, 3)}
    import torch
    summary["gpu"] = torch.cuda.get_device_name(0)
    if args.split == "source_val":
        summary.update(valid_sql_rate=sum(d["sql_valid"] for d in details) / n,
                       exact_match_rate=sum(d["exact_match"] for d in details) / n)
    elif args.split == "adversarial":
        summary["statuses"] = dict(Counter(d["status"] for d in details))
    else:
        summary.update(strict_execution_accuracy=sum(d["strict_match"] for d in details) / n,
                       tolerant_execution_accuracy=sum(d["tolerant_match"] for d in details) / n,
                       executable_rate=sum(d["executed"] for d in details) / n,
                       labels=dict(Counter(d["label"] for d in details).most_common()))
        by_lang = defaultdict(Counter)
        for d in details:
            by_lang[d["language"]]["n"] += 1
            by_lang[d["language"]]["strict"] += d["strict_match"]
            by_lang[d["language"]]["tolerant"] += d["tolerant_match"]
        summary["by_language"] = {k: dict(v) for k, v in by_lang.items()}
    stem = f"{args.split}_{args.tag}"
    with (out_dir / f"{stem}_predictions.jsonl").open("w", encoding="utf-8") as fh:
        for d in details:
            fh.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
