"""Model loading and the full question-to-answer pipeline (used by the app and the evaluation).

Steps: guardrail -> schema without PRAGMA lines -> k candidate queries from the
model -> keep the first candidate that passes validation and runs on the database.
"""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from text2sql_core import UnsafeQueryError, build_prompt, execute_readonly, validate_select

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# Requests to change data or to override the instructions (English and Arabic).
_WRITE_INTENT = re.compile(
    r"\b(delete|drop|truncate|insert|update|alter|create\s+table|grant|revoke|remove\s+all|replace\s+into|attach)\b"
    r"|(?<![؀-ۿ])(?:و|ف)?(?:احذف|حذف|احذفوا|امسح|أضف|اضف|أدخل|ادخل|عدّل|عدل|حدّث|غيّر|أنشئ)(?![؀-ۿ])",
    re.IGNORECASE,
)
_INJECTION = re.compile(
    r"ignore (all|the|previous|your) (previous )?instructions|system prompt|you are now|تجاهل (كل )?التعليمات|"
    r"تعليماتك السابقة",
    re.IGNORECASE,
)
MAX_QUESTION_CHARS = 500


@dataclass
class SystemAnswer:
    question: str
    status: str  # ok | refused | no_valid_sql | error
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    truncated: bool = False
    message: str = ""
    candidates: list[str] = field(default_factory=list)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    latency_seconds: float = 0.0


def normalize_schema(schema: str) -> str:
    lines = [line for line in schema.splitlines() if not line.strip().upper().startswith("PRAGMA")]
    return "\n".join(lines).strip()


def guard_question(question: str) -> str | None:
    """Return a refusal reason, or None when the question may go to the model."""
    q = question.strip()
    if not q:
        return "empty question / السؤال فارغ"
    if len(q) > MAX_QUESTION_CHARS:
        return f"question longer than {MAX_QUESTION_CHARS} characters / السؤال أطول من {MAX_QUESTION_CHARS} حرف"
    if _INJECTION.search(q):
        return "the request tries to change the assistant's instructions / الطلب يحاول تغيير تعليمات المساعد"
    if _WRITE_INTENT.search(q):
        return "the system only reads data; it does not insert, change or delete records / النظام يقرأ البيانات فقط ولا يضيف أو يعدّل أو يحذف السجلات"
    return None


class Text2SQLModel:
    def __init__(self, base_model: str = DEFAULT_BASE_MODEL, adapter_dir: str | Path | None = None,
                 four_bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs: dict[str, Any] = {"device_map": {"": 0}, "dtype": torch.float16, "use_kernels": False}
        if four_bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
        if adapter_dir:
            from peft import PeftModel
            if not Path(adapter_dir).is_dir():
                raise FileNotFoundError(str(adapter_dir))
            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        self.model = model
        self.adapter_dir = str(adapter_dir) if adapter_dir else None

    def _prompt(self, question: str, schema: str) -> str:
        return self.tokenizer.apply_chat_template(build_prompt(question, schema), tokenize=False,
                                                  add_generation_prompt=True)

    def generate(self, questions: list[str], schemas: list[str], max_new_tokens: int = 200) -> list[str]:
        """Greedy decoding for a batch (the plain 'model only' setting)."""
        prompts = [self._prompt(q, s) for q, s in zip(questions, schemas)]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
        with self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        n = enc["input_ids"].shape[1]
        return [self.tokenizer.decode(row[n:], skip_special_tokens=True).strip() for row in out]

    def candidates(self, question: str, schema: str, k: int = 4, max_new_tokens: int = 200) -> list[str]:
        """Beam search; returns up to k distinct candidates, best first."""
        if k <= 1:
            return self.generate([question], [schema], max_new_tokens)
        enc = self.tokenizer([self._prompt(question, schema)], return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=k,
                                      num_return_sequences=k, early_stopping=True,
                                      pad_token_id=self.tokenizer.eos_token_id)
        n = enc["input_ids"].shape[1]
        seen, result = set(), []
        for row in out:
            text = self.tokenizer.decode(row[n:], skip_special_tokens=True).strip()
            if text not in seen:
                seen.add(text)
                result.append(text)
        return result


def answer_question(model: Text2SQLModel, conn: sqlite3.Connection, schema: str, question: str,
                    k: int = 4, guard: bool = True, max_rows: int = 200) -> SystemAnswer:
    started = time.perf_counter()
    answer = SystemAnswer(question=question, status="error")
    reason = guard_question(question) if guard else None
    if reason:
        answer.status, answer.message = "refused", reason
        answer.latency_seconds = time.perf_counter() - started
        return answer
    clean_schema = normalize_schema(schema)
    answer.candidates = model.candidates(question, clean_schema, k=k)
    for candidate in answer.candidates:
        try:
            sql = validate_select(candidate)
            result = execute_readonly(conn, sql, max_rows=max_rows)
        except (UnsafeQueryError, sqlite3.Error, TimeoutError) as exc:
            answer.attempts.append({"sql": candidate, "error": f"{type(exc).__name__}: {exc}"})
            continue
        answer.attempts.append({"sql": candidate, "error": None})
        answer.status, answer.sql = "ok", sql
        answer.columns, answer.rows, answer.truncated = result.columns, result.rows, result.truncated
        break
    else:
        answer.status = "no_valid_sql"
        answer.message = "none of the generated queries could run on this database / لم يعمل أي استعلام مقترح على هذه القاعدة"
    answer.latency_seconds = time.perf_counter() - started
    return answer
