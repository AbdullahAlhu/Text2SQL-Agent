"""Bilingual Streamlit interface for the Text-to-SQL prototype."""
from __future__ import annotations

import hashlib
import io
import os
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from inference import answer_question
from text2sql_core import (
    UnsafeQueryError,
    discover_schema,
    excel_to_sqlite,
    sqlite_file_to_memory,
)

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_ADAPTER = PROJECT_DIR / "models/phase04_qlora_v2/final_adapter"
DEFAULT_DB = PROJECT_DIR / "databases/hr_demo.sqlite"


st.set_page_config(page_title="مساعد تحويل اللغة إلى SQL", page_icon="🧠", layout="wide")
LANG = st.sidebar.selectbox("اللغة / Language", ["العربية", "English"], index=0)
AR = LANG == "العربية"
T = {
    "title": "مساعد الاستعلام عن البيانات" if AR else "Ask your data",
    "subtitle": "ارفع قاعدة بيانات أو ملفًا، ثم اطرح سؤالك بالعربية أو الإنجليزية." if AR else "Upload a database or file, then ask a question in Arabic or English.",
    "upload": "قاعدة بيانات أو ملف Excel/CSV" if AR else "Database or Excel/CSV file",
    "question": "ما البيانات التي تريد الاستعلام عنها؟" if AR else "What would you like to know?",
    "run": "إنشاء الاستعلام وتنفيذه" if AR else "Generate and run query",
    "clear": "مسح سجل المحادثة" if AR else "Clear conversation",
    "schema": "مخطط قاعدة البيانات" if AR else "Database schema",
    "sql": "استعلام SQL" if AR else "SQL query",
    "results": "النتائج" if AR else "Results",
    "db_missing": "ارفع ملف Excel أو CSV أو SQLite للبدء." if AR else "Upload an Excel, CSV, or SQLite file to begin.",
    "no_rows": "لم يُرجع الاستعلام أي صفوف." if AR else "The query returned no rows.",
    "safety": "للنموذج الأولي والتجارب المحلية. لا ترفع بيانات حساسة إلى خدمة عامة." if AR else "Prototype for local experimentation. Do not upload sensitive data to a public service.",
    "only_sql": "يُسمح بتنفيذ استعلامات القراءة فقط (SELECT)." if AR else "Only read-only SELECT queries can be executed.",
}


@st.cache_resource(show_spinner=False)
def load_model(base_model: str, adapter_path: str | None):
    from inference import Text2SQLModel
    four_bit = os.environ.get("TEXT2SQL_FP16", "0") != "1"
    return Text2SQLModel(base_model, adapter_path or None, four_bit=four_bit)


def connect_upload(uploaded) -> tuple[sqlite3.Connection | None, str | None]:
    """Load the selected file into an in-memory SQLite connection."""
    if uploaded is None:
        demo = os.environ.get("HR_DEMO_DB_PATH", str(DEFAULT_DB))
        if not demo or not Path(demo).is_file():
            return None, None
        data = Path(demo).read_bytes()
        label = Path(demo).name
    else:
        data = uploaded.getvalue()
        label = uploaded.name
    digest = hashlib.sha256(data).hexdigest()
    if st.session_state.get("db_digest") == digest:
        return st.session_state.db_conn, st.session_state.db_label
    previous = st.session_state.get("db_conn")
    if previous is not None:
        previous.close()

    suffix = Path(label).suffix.casefold()
    if suffix in {".xlsx", ".xlsm"}:
        conn = excel_to_sqlite(data, label)
    elif suffix in {".sqlite", ".sqlite3", ".db"}:
        conn = sqlite_file_to_memory(data)
    elif suffix == ".csv":
        frame = pd.read_csv(io.BytesIO(data))
        if frame.empty or len(frame.columns) == 0:
            raise ValueError("The CSV file contains no tabular data.")
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        frame.to_sql("uploaded_data", conn, index=False, if_exists="replace")
    else:
        raise ValueError("Choose an xlsx, xlsm, csv, sqlite, sqlite3, or db file.")

    st.session_state.db_conn = conn
    st.session_state.db_digest = digest
    st.session_state.db_label = label
    return conn, label


st.title(f"🧠 {T['title']}")
st.caption(T["subtitle"])
st.info(T["safety"])
st.caption(T["only_sql"])
upload = st.sidebar.file_uploader(
    T["upload"], type=["xlsx", "xlsm", "csv", "sqlite", "sqlite3", "db"]
)
try:
    conn, db_label = connect_upload(upload)
except Exception as exc:
    st.sidebar.error(f"تعذرت قراءة الملف / Could not read file: {exc}")
    conn, db_label = None, None

if "history" not in st.session_state:
    st.session_state.history = []
if st.sidebar.button(T["clear"]):
    st.session_state.history = []
    st.rerun()

if conn is None:
    st.info(T["db_missing"])
else:
    schema = discover_schema(conn)
    table_count = len(conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall())
    st.sidebar.success(f"{db_label} · {table_count} tables")
    with st.expander(T["schema"]):
        st.code(schema, language="sql")
    question = st.text_area(T["question"], height=90)
    if st.button(T["run"], type="primary", disabled=not question.strip()):
        adapter = os.environ.get("TEXT2SQL_ADAPTER_DIR", str(DEFAULT_ADAPTER))
        base_model = os.environ.get("TEXT2SQL_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
        beams = int(os.environ.get("TEXT2SQL_BEAMS", "4"))
        try:
            with st.spinner("أُنشئ الاستعلام وأتحقق منه…" if AR else "Generating and checking SQL…"):
                model = load_model(base_model, adapter)
                answer = answer_question(model, conn, schema, question, k=beams)
            if answer.status == "refused":
                st.warning(("رُفض الطلب: " if AR else "Request refused: ") + answer.message)
            elif answer.status != "ok":
                st.error(("تعذر إنشاء استعلام صالح لهذه القاعدة." if AR else "Could not produce a query that runs on this database."))
                with st.expander("المحاولات / Attempts"):
                    for attempt in answer.attempts:
                        st.code(attempt["sql"], language="sql")
                        st.caption(attempt["error"] or "")
            else:
                st.session_state.history.append({"question": question.strip(), "sql": answer.sql})
                st.subheader(T["sql"])
                st.code(answer.sql, language="sql")
                st.caption(f"⏱ {answer.latency_seconds:.2f}s · {len(answer.candidates)} candidate(s)")
                st.subheader(T["results"])
                if answer.rows:
                    frame = pd.DataFrame(answer.rows, columns=answer.columns)
                    st.dataframe(frame, use_container_width=True, hide_index=True)
                    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
                    if len(frame.columns) > 1 and numeric and len(frame) > 1:
                        st.bar_chart(frame.set_index(frame.columns[0])[numeric[0]])
                    if answer.truncated:
                        st.caption("عُرض أول 200 صف فقط." if AR else "Only the first 200 rows are shown.")
                else:
                    st.info(T["no_rows"])
        except FileNotFoundError:
            st.error("لم يُعثر على المحوّل. اضبط TEXT2SQL_ADAPTER_DIR." if AR else "Adapter not found; set TEXT2SQL_ADAPTER_DIR.")
        except RuntimeError as exc:
            if "CUDA is not available" in str(exc):
                st.error("يلزم وجود GPU يدعم CUDA على هذا الجهاز." if AR else "A CUDA GPU is required on this machine.")
            else:
                st.error(f"خطأ في النموذج / Model error: {exc}")
        except UnsafeQueryError as exc:
            st.error(f"رُفض الاستعلام / Query rejected: {exc}")
        except TimeoutError as exc:
            st.error(f"انتهت مهلة الاستعلام / Query timed out: {exc}")
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")

if st.session_state.get("history"):
    with st.expander("سجل المحادثة" if AR else "Conversation history"):
        for i, turn in enumerate(st.session_state.history, 1):
            st.markdown(f"**{i}. {turn['question']}**")
            st.code(turn["sql"], language="sql")
