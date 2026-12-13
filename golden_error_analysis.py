"""Re-score saved Golden predictions and label each failure.

Runs the stored SQL again on databases/hr_demo.sqlite; no model is loaded.

  python golden_error_analysis.py --run base=<predictions.jsonl> --run v2=<predictions.jsonl>
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from metrics import classify_failure, rows_from_expected, run_sql, strict_match, tolerant_match


def score_predictions(golden: list[dict], predictions: dict[str, str], db_path: Path) -> list[dict]:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    out = []
    for row in golden:
        pred = predictions.get(row["example_id"], "")
        _, expected_rows = rows_from_expected(row["expected_result"], row.get("expected_columns"))
        error = None
        strict = tolerant = False
        try:
            _, actual = run_sql(conn, pred)
            strict = strict_match(expected_rows, actual)
            tolerant = strict or tolerant_match(expected_rows, actual)
        except Exception as exc:  # invalid SQL or runtime error
            error = f"{type(exc).__name__}: {exc}"
        label = classify_failure(error, pred, row["answer"], strict, tolerant, row["question"])
        out.append({
            "example_id": row["example_id"],
            "language": row["language"],
            "category": row["category"],
            "question": row["question"],
            "gold_sql": row["answer"],
            "predicted_sql": pred,
            "strict_match": strict,
            "tolerant_match": tolerant,
            "executed": error is None,
            "error": error,
            "label": label,
        })
    conn.close()
    return out


def summarize(details: list[dict]) -> dict:
    n = len(details)
    by_lang = defaultdict(lambda: Counter())
    for d in details:
        c = by_lang[d["language"]]
        c["n"] += 1
        c["strict"] += d["strict_match"]
        c["tolerant"] += d["tolerant_match"]
        c["executed"] += d["executed"]
    return {
        "examples": n,
        "strict_execution_accuracy": sum(d["strict_match"] for d in details) / n,
        "tolerant_execution_accuracy": sum(d["tolerant_match"] for d in details) / n,
        "executable_rate": sum(d["executed"] for d in details) / n,
        "by_language": {k: dict(v) for k, v in by_lang.items()},
        "labels": dict(Counter(d["label"] for d in details).most_common()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--run", action="append", required=True,
                        help="name=path to a predictions jsonl with example_id and predicted_sql")
    parser.add_argument("--out", default="outputs/error_analysis")
    args = parser.parse_args()
    project = Path(args.project_dir)
    golden = [json.loads(l) for l in (project / "data/golden_test/hr_golden_test_v1.jsonl").open(encoding="utf-8") if l.strip()]
    db = project / "databases/hr_demo.sqlite"
    out_dir = project / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    all_details = {}
    summary = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        preds = {}
        for line in Path(path).open(encoding="utf-8"):
            if line.strip():
                item = json.loads(line)
                preds[item["example_id"]] = item.get("predicted_sql") or item.get("final_sql") or ""
        details = score_predictions(golden, preds, db)
        all_details[name] = details
        summary[name] = summarize(details)
        with (out_dir / f"golden_{name}_labelled.jsonl").open("w", encoding="utf-8") as fh:
            for d in details:
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    names = list(all_details)
    if len(names) >= 2:
        a, b = names[0], names[1]
        pairs = Counter()
        for da, db_ in zip(all_details[a], all_details[b]):
            pairs[f"{a}={'ok' if da['strict_match'] else 'x'} / {b}={'ok' if db_['strict_match'] else 'x'}"] += 1
        summary["paired_strict"] = dict(pairs)
        cats = defaultdict(lambda: Counter())
        for da, db_ in zip(all_details[a], all_details[b]):
            cats[da["category"]]["n"] += 1
            cats[da["category"]][a] += da["strict_match"]
            cats[da["category"]][b] += db_["strict_match"]
        summary["by_category_strict"] = {k: dict(v) for k, v in sorted(cats.items())}

    (out_dir / "golden_error_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_category_strict"} if isinstance(v, dict) else v
                      for k, v in summary.items() if k != "by_category_strict"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
