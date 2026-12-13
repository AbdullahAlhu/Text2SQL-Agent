"""Check that no Golden question or SQL appears in any training or validation file."""
import json
import re
from pathlib import Path


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().casefold().rstrip(";?.؟"))


def load(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


golden = load("data/golden_test/hr_golden_test_v1.jsonl")
gq = {norm(r["question"]) for r in golden}
gs = {norm(r["answer"]) for r in golden}
report = {}
for name, path in {
    "sql_create_context_train": "data/processed/source_splits/train.jsonl",
    "sql_create_context_validation": "data/processed/source_splits/validation.jsonl",
    "synthetic_train": "data/synthetic/synthetic_train.jsonl",
    "synthetic_validation": "data/synthetic/synthetic_validation.jsonl",
}.items():
    rows = load(path)
    report[name] = {
        "rows": len(rows),
        "same_question_as_golden": sum(norm(r["question"]) in gq for r in rows),
        "same_sql_as_golden": sum(norm(r["answer"]) in gs for r in rows),
        "mentions_hr_tables": sum(bool(re.search(r"\b(employees|employee_projects)\b", r.get("context", ""))) for r in rows),
    }
Path("outputs/evaluation_v2/golden_overlap_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
