"""Core helpers for the multilingual Text-to-SQL prototype.

The module deliberately limits execution to a single read-only SELECT statement.
Uploaded spreadsheets are imported into an in-memory SQLite database.
"""
from __future__ import annotations

import io
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, BinaryIO

import pandas as pd
import sqlglot
from sqlglot import exp


MAX_ROWS = 200
QUERY_TIMEOUT_SECONDS = 5
MAX_SHEETS = 30
MAX_EXCEL_ROWS = 100_000


class UnsafeQueryError(ValueError):
    """Raised when SQL is not a single read-only SELECT query."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool = False


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _identifier(value: str, fallback: str) -> str:
    value = unicodedata.normalize("NFKC", str(value or "")).strip()
    value = re.sub(r"[^\w]+", "_", value, flags=re.UNICODE).strip("_")
    if not value:
        value = fallback
    if value[0].isdigit():
        value = "t_" + value
    return value[:60]


def _unique_names(values: list[str], fallback_prefix: str) -> list[str]:
    names: list[str] = []
    used: set[str] = set()
    for index, value in enumerate(values, start=1):
        base = _identifier(value, f"{fallback_prefix}_{index}")
        candidate = base
        suffix = 2
        while candidate.casefold() in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate.casefold())
        names.append(candidate)
    return names


def _sqlite_type(series: pd.Series) -> str:
    values = series.dropna()
    if values.empty:
        return "TEXT"
    sample = values.iloc[0]
    if isinstance(sample, bool):
        return "INTEGER"
    if isinstance(sample, int):
        return "INTEGER"
    if isinstance(sample, float):
        return "REAL"
    return "TEXT"


def _find_header_row(raw: pd.DataFrame, scan_rows: int = 40) -> int | None:
    """Find a likely table header in a formatted workbook with title rows."""
    best_row: int | None = None
    best_count = 0
    for row_index in range(min(scan_rows, len(raw))):
        row = raw.iloc[row_index]
        count = sum(not pd.isna(value) and str(value).strip() for value in row)
        if count > best_count:
            best_row, best_count = row_index, count
    return best_row if best_count >= 2 else None


def excel_to_sqlite(upload: bytes | BinaryIO, filename: str = "upload.xlsx") -> sqlite3.Connection:
    """Import each usable worksheet as a table in a private in-memory database."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("PRAGMA foreign_keys=ON")

    try:
        workbook = pd.ExcelFile(io.BytesIO(upload) if isinstance(upload, bytes) else upload)
    except Exception as exc:
        conn.close()
        raise ValueError(f"Could not read the Excel workbook: {exc}") from exc

    sheet_names = workbook.sheet_names[:MAX_SHEETS]
    # Ignore the presentation/reference tabs in the provided HR demonstration workbook.
    demo_meta = {"overview", "schema", "relationships", "100 examples"}
    if {name.casefold() for name in sheet_names} >= demo_meta:
        sheet_names = [name for name in sheet_names if name.casefold() not in demo_meta]

    tables: set[str] = set()
    for sheet_name in sheet_names:
        raw = pd.read_excel(workbook, sheet_name=sheet_name, header=None, dtype=object)
        header_row = _find_header_row(raw)
        if header_row is None or header_row + 1 >= len(raw):
            continue
        headers = ["" if pd.isna(v) else str(v).strip() for v in raw.iloc[header_row].tolist()]
        data = raw.iloc[header_row + 1 :].copy()
        # Discard fully empty columns and rows; formatted workbook title rows are already skipped.
        keep_cols = [i for i, name in enumerate(headers) if name]
        if not keep_cols:
            continue
        data = data.iloc[:, keep_cols]
        headers = [headers[i] for i in keep_cols]
        data = data.dropna(how="all").head(MAX_EXCEL_ROWS)
        if data.empty:
            continue

        table = _identifier(sheet_name, "sheet")
        base, suffix = table, 2
        while table.casefold() in tables:
            table, suffix = f"{base}_{suffix}", suffix + 1
        tables.add(table.casefold())
        columns = _unique_names(headers, "column")
        definitions = [
            f"{_quote_identifier(name)} {_sqlite_type(data.iloc[:, i])}"
            for i, name in enumerate(columns)
        ]
        conn.execute(
            f"CREATE TABLE {_quote_identifier(table)} ({', '.join(definitions)})"
        )
        placeholders = ",".join("?" for _ in columns)
        values = [
            tuple(None if pd.isna(v) else v.item() if hasattr(v, "item") else v for v in row)
            for row in data.itertuples(index=False, name=None)
        ]
        conn.executemany(
            f"INSERT INTO {_quote_identifier(table)} VALUES ({placeholders})", values
        )
    conn.commit()
    if not list_tables(conn):
        conn.close()
        raise ValueError("No usable table was found in the uploaded workbook.")
    return conn


def sqlite_file_to_memory(upload: bytes) -> sqlite3.Connection:
    """Copy a user-supplied SQLite file into memory before exposing it read-only."""
    target = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        if not hasattr(target, "deserialize"):
            raise RuntimeError("This Python SQLite build cannot load uploaded databases in memory.")
        target.deserialize(upload)
    except Exception:
        target.close()
        raise
    target.execute("PRAGMA query_only=ON")
    return target


def list_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [row[0] for row in rows]


def discover_schema(conn: sqlite3.Connection) -> str:
    """Return database DDL, including keys and relationships, for model context."""
    chunks: list[str] = []
    for table in list_tables(conn):
        create_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        if create_row and create_row[0]:
            # Preserve declared primary/foreign keys instead of rebuilding a
            # column-only sketch that can mislead the text-to-SQL model.
            chunks.append(create_row[0].rstrip().rstrip(";") + ";")
            continue
        columns = conn.execute(f"PRAGMA table_info({_quote_identifier(table)})").fetchall()
        descriptions = ", ".join(
            f"{_quote_identifier(row[1])} {row[2] or 'TEXT'}" for row in columns
        )
        chunks.append(f"CREATE TABLE {_quote_identifier(table)} ({descriptions});")
    return "\n\n".join(chunks)


def validate_select(sql: str) -> str:
    """Normalize and allow one SELECT/CTE statement only."""
    cleaned = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql.strip(), flags=re.IGNORECASE)
    cleaned = cleaned.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeQueryError("The model returned an empty SQL query.")
    try:
        statements = sqlglot.parse(cleaned, read="sqlite")
    except Exception as exc:
        raise UnsafeQueryError(f"SQL could not be parsed: {exc}") from exc
    if len(statements) != 1 or statements[0] is None:
        raise UnsafeQueryError("Only one SQL statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise UnsafeQueryError("Only SELECT queries and read-only CTEs are allowed.")
    forbidden_names = {
        "insert", "update", "delete", "create", "drop", "alter", "command",
        "transaction", "commit", "rollback", "copy", "attach", "detach", "pragma",
    }
    if any(type(node).__name__.casefold() in forbidden_names for node in tree.walk()):
        raise UnsafeQueryError("The query contains a forbidden operation.")
    return cleaned


def execute_readonly(
    conn: sqlite3.Connection,
    sql: str,
    max_rows: int = MAX_ROWS,
    timeout_seconds: int = QUERY_TIMEOUT_SECONDS,
) -> QueryResult:
    """Execute only validated reads with a short SQLite execution deadline."""
    query = validate_select(sql)
    deadline = time.monotonic() + timeout_seconds
    conn.execute("PRAGMA query_only=ON")
    denied_names = (
        "SQLITE_INSERT", "SQLITE_UPDATE", "SQLITE_DELETE", "SQLITE_CREATE_INDEX",
        "SQLITE_CREATE_TABLE", "SQLITE_CREATE_TEMP_INDEX", "SQLITE_CREATE_TEMP_TABLE",
        "SQLITE_CREATE_TEMP_TRIGGER", "SQLITE_CREATE_TEMP_VIEW", "SQLITE_CREATE_TRIGGER",
        "SQLITE_CREATE_VIEW", "SQLITE_DROP_INDEX", "SQLITE_DROP_TABLE", "SQLITE_DROP_TEMP_INDEX",
        "SQLITE_DROP_TEMP_TABLE", "SQLITE_DROP_TEMP_TRIGGER", "SQLITE_DROP_TEMP_VIEW",
        "SQLITE_DROP_TRIGGER", "SQLITE_DROP_VIEW", "SQLITE_ALTER_TABLE", "SQLITE_ATTACH",
        "SQLITE_DETACH", "SQLITE_PRAGMA", "SQLITE_TRANSACTION", "SQLITE_SAVEPOINT",
        "SQLITE_REINDEX", "SQLITE_ANALYZE", "SQLITE_CREATE_VTABLE", "SQLITE_DROP_VTABLE",
    )
    denied_actions = {getattr(sqlite3, name) for name in denied_names if hasattr(sqlite3, name)}
    conn.set_authorizer(
        lambda action, _arg1, _arg2, _database, _trigger: (
            sqlite3.SQLITE_DENY if action in denied_actions else sqlite3.SQLITE_OK
        )
    )
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cursor = conn.execute(query)
        columns = [description[0] for description in (cursor.description or [])]
        rows = cursor.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        return QueryResult(columns, [tuple(row) for row in rows[:max_rows]], truncated)
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).casefold():
            raise TimeoutError(f"The query exceeded the {timeout_seconds}-second time limit.") from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)
        conn.set_authorizer(None)


def build_prompt(question: str, schema: str) -> list[dict[str, str]]:
    """Match the exact system/user message structure used by the SFT formatter."""
    return [
        {
            "role": "system",
            "content": (
                "You convert natural-language questions and database schemas into "
                "one valid SQLite SELECT query. Return only SQL."
            ),
        },
        {
            "role": "user",
            "content": f"Schema:\n{schema.strip()}\n\nQuestion:\n{question.strip()}",
        },
    ]

