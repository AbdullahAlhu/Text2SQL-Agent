"""Result-comparison metrics used by all evaluation scripts.

strict_match: same rows and same values in every column (row order ignored).
tolerant_match: same rows, but the answer may have extra or missing whole
columns; floats are compared to 2 decimals. We report it next to the strict
score to show how many misses are only about which columns were selected.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from itertools import permutations
from typing import Any

import sqlglot
from sqlglot import exp

from text2sql_core import execute_readonly, validate_select


def _norm(value: Any, digits: int = 6) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        value = round(value, digits)
        return int(value) if value.is_integer() else value
    return value


def rows_from_expected(expected: Any, columns: list[str] | str | None) -> tuple[list[str], list[list[Any]]] | None:
    if expected is None:
        return None
    if isinstance(expected, str):
        try:
            expected = json.loads(expected)
        except json.JSONDecodeError:
            return None
    if isinstance(columns, str):
        columns = [part.strip() for part in columns.split(",") if part.strip()]
    rows: list[list[Any]] = []
    for row in expected:
        if isinstance(row, dict):
            keys = columns or list(row.keys())
            columns = list(keys)
            rows.append([row.get(key) for key in keys])
        else:
            rows.append(list(row) if isinstance(row, (list, tuple)) else [row])
    return list(columns or []), rows


def _multiset(rows: list[list[Any]], digits: int) -> Counter:
    return Counter(json.dumps([_norm(v, digits) for v in row], ensure_ascii=False, default=str) for row in rows)


def strict_match(expected_rows: list[list[Any]], actual_rows: list[list[Any]]) -> bool:
    return _multiset(expected_rows, 6) == _multiset(actual_rows, 6)


def _column(rows: list[list[Any]], index: int, digits: int) -> Counter:
    return Counter(json.dumps(_norm(row[index], digits), default=str) for row in rows)


def tolerant_match(expected_rows: list[list[Any]], actual_rows: list[list[Any]], digits: int = 2) -> bool:
    """Shared columns line up row for row; extra or missing columns are allowed."""
    if len(expected_rows) != len(actual_rows):
        return False
    if not expected_rows:
        return True
    n_exp, n_act = len(expected_rows[0]), len(actual_rows[0])
    if n_exp == 0 or n_act == 0:
        return False
    exp_cols = [_column(expected_rows, i, digits) for i in range(n_exp)]
    act_cols = [_column(actual_rows, j, digits) for j in range(n_act)]
    candidates = {i: [j for j in range(n_act) if exp_cols[i] == act_cols[j]] for i in range(n_exp)}
    # match the smaller column set into the larger one
    small_is_expected = n_exp <= n_act
    small = range(n_exp) if small_is_expected else range(n_act)
    options = (
        candidates if small_is_expected
        else {j: [i for i in range(n_exp) if exp_cols[i] == act_cols[j]] for j in range(n_act)}
    )
    if any(not options[k] for k in small):
        return False
    small = list(small)
    def assignments(position: int, used: set[int], current: list[int]):
        if position == len(small):
            yield list(current)
            return
        for target in options[small[position]]:
            if target not in used:
                used.add(target)
                current.append(target)
                yield from assignments(position + 1, used, current)
                current.pop()
                used.discard(target)
    tried = 0
    for mapping in assignments(0, set(), []):
        tried += 1
        if tried > 5000:
            break
        if small_is_expected:
            e_proj = [[row[i] for i in small] for row in expected_rows]
            a_proj = [[row[j] for j in mapping] for row in actual_rows]
        else:
            e_proj = [[row[i] for i in mapping] for row in expected_rows]
            a_proj = [[row[j] for j in small] for row in actual_rows]
        if _multiset(e_proj, digits) == _multiset(a_proj, digits):
            return True
    return False


def run_sql(conn: sqlite3.Connection, sql: str, max_rows: int = 10_000):
    """Execute a validated read-only query; returns (columns, rows) or raises."""
    result = execute_readonly(conn, sql, max_rows=max_rows)
    return result.columns, [list(row) for row in result.rows]


def tables_in(sql: str) -> set[str]:
    try:
        tree = sqlglot.parse_one(validate_select(sql), read="sqlite")
    except Exception:
        return set()
    return {table.name.casefold() for table in tree.find_all(exp.Table)}


def classify_failure(error: str | None, pred_sql: str, gold_sql: str,
                     strict: bool, tolerant: bool, question: str) -> str:
    """Coarse error taxonomy used in the report's error analysis."""
    if strict:
        return "correct"
    if error:
        low = error.casefold()
        if "no such function" in low:
            return "non_sqlite_function"
        if "no such table" in low:
            return "hallucinated_table"
        if "no such column" in low:
            return "hallucinated_or_misattributed_column"
        if "validation" in low or "parse" in low or "syntax" in low or "misuse" in low:
            return "invalid_sql"
        return "execution_error"
    if tolerant:
        return "column_choice_only"
    extra_tables = tables_in(pred_sql) - tables_in(gold_sql)
    if extra_tables:
        return "unnecessary_join"
    if re.search(r"[؀-ۿ]", pred_sql):
        return "arabic_literal_not_mapped"
    return "wrong_logic"
