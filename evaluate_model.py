"""Generate exact-match and execution metrics for the fine-tuned adapter.

Default inputs target the existing Google Drive project layout. The validation
split is evaluated in full; the 100-example golden set is evaluated separately.
Run only after mounting Drive and copying text2sql_core.py beside this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sqlglot
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from text2sql_core import UnsafeQueryError, build_prompt, execute_readonly, validate_select


def read_jsonl(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def normalized_sql(sql: str) -> str | None:
    try:
        valid = validate_select(sql)
        tree = sqlglot.parse_one(valid, read="sqlite")
        return tree.sql(dialect="sqlite", pretty=False).casefold().rstrip(";")
    except Exception:
        return None


def normalize_value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, (list, tuple)):
        return [normalize_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): normalize_value(val) for key, val in value.items()}
    return value


def comparable_rows(value: Any, columns: list[str] | None = None) -> list[list[Any]] | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, list):
        return None
    if isinstance(columns, str):
        columns = [part.strip() for part in columns.split(",") if part.strip()]
    output = []
    for row in value:
        if isinstance(row, dict):
            keys = columns or list(row.keys())
            output.append([normalize_value(row.get(key)) for key in keys])
        elif isinstance(row, (tuple, list)):
            output.append([normalize_value(item) for item in row])
        else:
            output.append([normalize_value(row)])
    # SQL row order is unspecified unless ORDER BY is used. Golden candidates
    # store expected values, so compare as multisets while preserving duplicates.
    return sorted(output, key=lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True))


def load_model(base_model: str, adapter_dir: Path | None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Connect the Colab T4 runtime first.")
    if adapter_dir is not None and not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant,
        device_map={"": 0},
        dtype=torch.float16,
    )
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return tokenizer, model


def sample_key(index: int, row: dict[str, Any]) -> str:
    stable = json.dumps(
        [index, row.get("question"), row.get("context", row.get("schema")),
         row.get("answer", row.get("expected_sql")), "sft-training-format-v1"],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(stable.encode("utf-8")).hexdigest()


def read_prediction_cache(path: Path) -> dict[str, str]:
    cached: dict[str, str] = {}
    if not path.is_file():
        return cached
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
                if item.get("key"):
                    cached[item["key"]] = item.get("prediction", "")
            except json.JSONDecodeError:
                # Ignore a final incomplete line if the runtime stopped mid-write.
                continue
    return cached


def generate_split(rows, tokenizer, model, batch_size: int, max_length: int,
                   max_new_tokens: int, cache_path: Path) -> list[str]:
    cached = read_prediction_cache(cache_path)
    missing_indices = [i for i, row in enumerate(rows) if sample_key(i, row) not in cached]
    if missing_indices:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(missing_indices), batch_size):
        indices = missing_indices[offset : offset + batch_size]
        batch = [rows[index] for index in indices]
        prompts = []
        for row in batch:
            question = row.get("question", "")
            schema = row.get("context", row.get("schema", ""))
            if not question or not schema:
                prompts.append("")
                continue
            prompts.append(
                tokenizer.apply_chat_template(
                    build_prompt(question, schema),
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        predictions = []
        prompt_len = encoded["input_ids"].shape[1]
        for batch_index, row in enumerate(batch):
            if not prompts[batch_index]:
                predictions.append("")
            else:
                predictions.append(
                    tokenizer.decode(generated[batch_index, prompt_len:], skip_special_tokens=True).strip()
                )
        # Persist each completed batch to Drive so an interrupted run can resume.
        with cache_path.open("a", encoding="utf-8") as handle:
            for index, prediction in zip(indices, predictions):
                key = sample_key(index, rows[index])
                entry = {"key": key, "row_index": index, "prediction": prediction}
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                cached[key] = prediction
            handle.flush()
            os.fsync(handle.fileno())
        done = len(rows) - (len(missing_indices) - (offset + len(indices)))
        print(f"Generated or resumed {done}/{len(rows)} | saved: {cache_path}", flush=True)
    return [cached.get(sample_key(index, row), "") for index, row in enumerate(rows)]


def evaluate_split(name, rows, predictions, db_path: Path | None = None):
    exact = valid = 0
    execution_attempts = execution_matches = execution_errors = 0
    details = []
    db_conn = None
    if db_path and db_path.is_file():
        import sqlite3
        db_conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        db_conn.execute("PRAGMA query_only=ON")

    for row, prediction in zip(rows, predictions):
        expected = row.get("answer", row.get("expected_sql", ""))
        pred_norm = normalized_sql(prediction)
        expected_norm = normalized_sql(expected) if expected else None
        is_valid = pred_norm is not None
        is_exact = bool(pred_norm and expected_norm and pred_norm == expected_norm)
        valid += int(is_valid)
        exact += int(is_exact)
        result_match = None
        error = None
        if name == "golden" and db_conn is not None:
            expected_rows = comparable_rows(row.get("expected_result"), row.get("expected_columns"))
            if expected_rows is not None:
                execution_attempts += 1
                try:
                    if not is_valid:
                        raise UnsafeQueryError("Generated SQL failed read-only validation")
                    result = execute_readonly(db_conn, prediction)
                    actual_rows = comparable_rows([list(item) for item in result.rows])
                    result_match = actual_rows == expected_rows
                    execution_matches += int(result_match)
                    execution_errors += int(not result_match)
                except Exception as exc:
                    execution_errors += 1
                    error = f"{type(exc).__name__}: {exc}"

        details.append({
            "example_id": row.get("example_id", row.get("source_row_id")),
            "language": row.get("language"),
            "question": row.get("question"),
            "expected_sql": expected,
            "predicted_sql": prediction,
            "sql_valid": is_valid,
            "exact_match": is_exact,
            "execution_match": result_match,
            "execution_error": error,
        })

    if db_conn is not None:
        db_conn.close()
    count = len(rows)
    lang_counts = Counter(row.get("language", "unspecified") for row in rows)
    summary = {
        "split": name,
        "examples": count,
        "valid_sql": valid,
        "valid_sql_rate": valid / count if count else None,
        "exact_match": exact,
        "exact_match_rate": exact / count if count else None,
        "languages": dict(lang_counts),
    }
    if name == "golden":
        summary.update({
            "execution_attempts": execution_attempts,
            "execution_matches": execution_matches,
            "execution_accuracy": execution_matches / execution_attempts if execution_attempts else None,
            "execution_errors": execution_errors,
        })
    return summary, details


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default="/content/drive/MyDrive/NLP_Text_to_SQL_Project")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument(
        "--base-only", action="store_true",
        help="Evaluate the unadapted base model as a comparison baseline.",
    )
    parser.add_argument("--validation-limit", type=int, default=0, help="0 evaluates all validation examples")
    parser.add_argument("--golden-limit", type=int, default=0, help="0 evaluates the full golden set")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    project = Path(args.project_dir)
    adapter = None if args.base_only else (
        Path(args.adapter_dir) if args.adapter_dir
        else project / "models/phase03_qlora_qwen25_1_5b/final_adapter"
    )
    run_tag = "base_only_sft_format_v1" if args.base_only else "adapter_sft_format_v1"
    validation_path = project / "data/processed/source_splits/validation.jsonl"
    golden_path = project / "data/golden_test/hr_golden_test_v1.jsonl"
    db_path = project / "databases/hr_demo.sqlite"
    output_dir = project / "outputs/evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not validation_path.is_file():
        raise FileNotFoundError(f"Validation file not found: {validation_path}")
    if not golden_path.is_file():
        raise FileNotFoundError(f"Golden set not found: {golden_path}")
    validation = read_jsonl(validation_path, args.validation_limit)
    golden = read_jsonl(golden_path, args.golden_limit)
    print(f"Validation rows: {len(validation)} | Golden rows: {len(golden)}", flush=True)
    tokenizer, model = load_model(args.base_model, adapter)

    started = time.time()
    validation_predictions = generate_split(
        validation, tokenizer, model, args.batch_size, args.max_length, args.max_new_tokens,
        output_dir / f"validation_predictions_{run_tag}_checkpoint.jsonl",
    )
    golden_predictions = generate_split(
        golden, tokenizer, model, args.batch_size, args.max_length, args.max_new_tokens,
        output_dir / f"golden_predictions_{run_tag}_checkpoint.jsonl",
    )
    validation_summary, validation_details = evaluate_split("validation", validation, validation_predictions)
    golden_summary, golden_details = evaluate_split("golden", golden, golden_predictions, db_path)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_jsonl(output_dir / f"validation_predictions_{timestamp}.jsonl", validation_details)
    write_jsonl(output_dir / f"golden_predictions_{timestamp}.jsonl", golden_details)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.base_model,
        "adapter": str(adapter) if adapter is not None else None,
        "evaluation_mode": "base_model_only" if args.base_only else "base_model_plus_adapter",
        "runtime_gpu": torch.cuda.get_device_name(0),
        "validation": validation_summary,
        "golden": golden_summary,
        "elapsed_seconds": round(time.time() - started, 2),
        "golden_set_policy": "held out from adapter training; evaluated only after adapter training",
        "limitations": [
            "Execution accuracy applies only to golden examples with stored expected results.",
            "SQL exact match is strict after SQLite-dialect formatting; semantically equivalent SQL may differ.",
        ],
    }
    report_path = output_dir / f"evaluation_summary_{timestamp}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "evaluation_summary_latest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved evaluation report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
