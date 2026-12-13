"""
Colab dataset preparation for b-mc2/sql-create-context.

Run after loading the Hugging Face dataset variable named dataset:
    %run -i /content/prepare_sql_dataset.py

The original dataset is retained unchanged. Duplicate rows, ambiguous prompts,
and SQLGlot parse failures are excluded from split files and written to review
files; parse failures are not labeled as confirmed bad SQL.
"""
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import sqlglot
from sqlglot import exp

PROJECT_DIR = Path("/content/drive/MyDrive/NLP_Text_to_SQL_Project")
RAW_DIR = PROJECT_DIR / "data/raw/sql_create_context_train"
OUT_DIR = PROJECT_DIR / "data/processed/source_splits"
REVIEW_DIR = PROJECT_DIR / "data/processed/review"
REPORT_DIR = PROJECT_DIR / "reports"

for folder in (RAW_DIR.parent, OUT_DIR, REVIEW_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

if "dataset" not in globals():
    raise RuntimeError(
        "The Hugging Face dataset variable is missing. Load it first with "
        'load_dataset("b-mc2/sql-create-context", split="train"), then run '
        "%run -i /content/prepare_sql_dataset.py"
    )

required = {"answer", "question", "context"}
if not required.issubset(set(dataset.column_names)):
    raise ValueError(f"Expected columns {sorted(required)}; got {dataset.column_names}")

# Keep a logical copy of the source dataset in Hugging Face format.
if not RAW_DIR.exists():
    dataset.save_to_disk(str(RAW_DIR))

def normalize(value):
    return re.sub(r"\s+", " ", value.strip()).casefold()

raw_rows = dataset.to_list()
missing_rows = []
seen_exact = set()
unique_rows = []
duplicate_count = 0

for source_row_id, row in enumerate(raw_rows):
    values = [row.get(key) for key in ("question", "context", "answer")]
    if not all(isinstance(value, str) and value.strip() for value in values):
        missing_rows.append({"source_row_id": source_row_id, **row})
        continue

    question, context, answer = (value.strip() for value in values)
    key = (normalize(question), normalize(context), normalize(answer))
    if key in seen_exact:
        duplicate_count += 1
        continue
    seen_exact.add(key)
    unique_rows.append({
        "source_row_id": source_row_id,
        "question": question,
        "context": context,
        "answer": answer,
    })

answers_by_prompt = defaultdict(set)
for row in unique_rows:
    prompt_key = (normalize(row["question"]), normalize(row["context"]))
    answers_by_prompt[prompt_key].add(normalize(row["answer"]))

ambiguous_keys = {
    key for key, answers in answers_by_prompt.items() if len(answers) > 1
}
splits = {"train": [], "validation": [], "source_test": []}
ambiguous_rows = []
parser_review_rows = []

valid_select_types = (exp.Select, exp.Union, exp.Intersect, exp.Except)

for row in unique_rows:
    prompt_key = (normalize(row["question"]), normalize(row["context"]))

    if prompt_key in ambiguous_keys:
        ambiguous_rows.append(row)
        continue

    try:
        parsed = sqlglot.parse(row["answer"].rstrip(";").strip(), read="sqlite")
        parse_ok = (
            len(parsed) == 1
            and parsed[0] is not None
            and isinstance(parsed[0], valid_select_types)
        )
    except Exception as exc:
        parse_ok = False
        row["parser_error"] = f"{type(exc).__name__}: {exc}"

    if not parse_ok:
        parser_review_rows.append(row)
        continue

    # Hash the prompt/schema pair so identical prompts cannot leak across splits.
    digest = hashlib.sha256(
        (prompt_key[0] + "\n" + prompt_key[1]).encode("utf-8")
    ).hexdigest()
    bucket = int(digest[:8], 16) % 100
    split_name = "train" if bucket < 80 else (
        "validation" if bucket < 90 else "source_test"
    )
    splits[split_name].append(row)

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

for split_name, rows in splits.items():
    write_jsonl(OUT_DIR / f"{split_name}.jsonl", rows)

write_jsonl(REVIEW_DIR / "ambiguous_prompts.jsonl", ambiguous_rows)
write_jsonl(REVIEW_DIR / "sql_parser_review.jsonl", parser_review_rows)
write_jsonl(REVIEW_DIR / "missing_fields.jsonl", missing_rows)

summary = {
    "dataset_id": "b-mc2/sql-create-context",
    "license": "CC-BY-4.0; retain attribution when redistributing",
    "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
    "raw_examples": len(raw_rows),
    "missing_or_empty_rows": len(missing_rows),
    "exact_duplicates_removed": duplicate_count,
    "ambiguous_prompt_rows_for_review": len(ambiguous_rows),
    "parser_unrecognized_rows_for_review": len(parser_review_rows),
    "split_counts": {key: len(value) for key, value in splits.items()},
    "split_method": (
        "Deterministic SHA-256 bucket over normalized question + schema; 80/10/10."
    ),
    "note": (
        "source_test is a source-dataset holdout, not the project golden test. "
        "Create the separate 100-example hand-written golden test before training."
    ),
    "paths": {
        "raw_dataset": str(RAW_DIR),
        "splits": str(OUT_DIR),
        "review": str(REVIEW_DIR),
    },
}
summary_path = REPORT_DIR / "dataset_preparation_summary.json"
summary_path.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)

print(json.dumps(summary, ensure_ascii=False, indent=2))
print("\nRaw source and split/review files saved under:", PROJECT_DIR)
