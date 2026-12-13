---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
language:
  - en
  - ar
tags:
  - text-to-sql
  - sqlite
  - qlora
  - lora
  - arabic
datasets:
  - b-mc2/sql-create-context
pipeline_tag: text-generation
---

# Qwen2.5-1.5B Text-to-SQL (Arabic/English) — QLoRA adapter v2

A LoRA adapter that turns an Arabic or English question plus a SQLite schema (`CREATE TABLE` statements) into one SQLite `SELECT` query. It was trained by our team for the NLP course project "Intelligent Text-to-SQL Agent". It is meant to run inside our agent, which validates and executes the query read-only. See the GitHub repository for the full system.

## How to use

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

base = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(
    base, device_map={"": 0}, dtype=torch.float16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
model = PeftModel.from_pretrained(model, "<hf-username>/qwen2.5-1.5b-text2sql-ar-en-qlora")

schema = open("hr_demo_schema.sql").read()
messages = [
    {"role": "system", "content": "You convert natural-language questions and database schemas into one valid SQLite SELECT query. Return only SQL."},
    {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion:\nكم عدد الموظفين في كل إدارة؟"},
]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
out = model.generate(ids, max_new_tokens=200, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

The prompt format above (system message, `Schema:` / `Question:`) must be kept: it is the format used in training.

## Training

| Item | Value |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct (1.54 B parameters) |
| Method | QLoRA: 4-bit NF4 base, double quantisation, bf16 compute during training |
| LoRA | r = 16, alpha = 32, dropout = 0.05, on q/k/v/o/gate/up/down projections (18.5 M trainable parameters, 1.18%) |
| Loss | on the SQL answer only (prompt tokens masked) |
| Data | 6,740 examples: 2,740 bilingual multi-table synthetic questions on 7 non-HR schemas + 4,000 sampled from b-mc2/sql-create-context |
| Schedule | 2 epochs, 844 steps, effective batch 16, lr 2e-4 cosine, 20 warm-up steps, max length 1,024 |
| Hardware / time | one NVIDIA RTX 5070 Ti (16 GB), 22.7 minutes |
| Checkpoint choice | epoch 2, chosen on two held-out synthetic schemas (logistics, film); the HR Golden test was not used |

## Evaluation

Execution accuracy on the team's HR Golden test (100 questions, 50 English + 50 Arabic, held out from training and tuning). The strict score requires the same columns and rows as the reference answer. The column-tolerant score accepts extra or missing whole columns. Full tables are in `report/results_tables.md` in the repository.

| Configuration | Strict EX | Column-tolerant EX | Executable | EN strict | AR strict | s / request |
|---|---:|---:|---:|---:|---:|---:|
| Untuned model (Qwen2.5-1.5B-Instruct, greedy) | 29.0% | 53.0% | 85.0% | 16/50 | 13/50 | 0.20 |
| Fine-tuned v1 (phase 03, sql-create-context only) | 12.0% | 22.0% | 58.0% | 9/50 | 3/50 | 0.21 |
| Fine-tuned v2 (phase 04, ours, greedy) | 84.0% | 91.0% | 97.0% | 42/50 | 42/50 | 0.28 |
| Full system (v2 + guardrail + k=4 beams + execution check) | 87.0% | 93.0% | 97.0% | 44/50 | 43/50 | 1.34 |
| Extra: untuned model inside the same full system | 32.0% | 75.0% | 98.0% | 18/50 | 14/50 | 0.75 |

The team saw the error categories of an earlier Golden run before designing the synthetic templates. No Golden question, value or schema was used, but these scores should be read as optimistic.

## Limits

- Trained mostly on template-generated questions: unusual phrasing, very long questions and schemas much larger than ~10 tables are weaker.
- Arabic values are matched to English database values only when the model can translate them (for example إدارة الهندسة → 'Engineering').
- Output is SQLite only. Always run it read-only and check the SQL. Never connect it to a production database.

## Licence and attribution

Adapter: Apache 2.0, the same as the base model. Training data includes b-mc2/sql-create-context (CC BY 4.0, derived from WikiSQL and Spider).
