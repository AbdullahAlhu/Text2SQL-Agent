# Text-to-SQL Agent for Arabic and English

You ask a question about a database in Arabic or English. The app writes a SQLite query, checks that it only reads data, runs it and shows the result as a table and a chart.

The model is Qwen2.5-1.5B-Instruct with a QLoRA adapter that we trained ourselves. Everything runs locally on one NVIDIA GPU, and it needs about 1.3 GB of GPU memory, so an RTX 2070 or a GTX 1650 is enough.

**Start with `report/report.pdf`.** It has the full write-up and all the results.

## Results on our HR test set (100 questions, 50 English + 50 Arabic)

| | Strict execution accuracy |
|---|---:|
| Qwen2.5-1.5B-Instruct, no fine-tuning | 29% |
| Our first adapter (v1) | 12% |
| Our final adapter (v2) | 84% |
| Full system (v2 + guardrail + 4 candidates + execution check) | 87% |

Section 6 of the report explains how these were measured, and section 4 explains why the last two numbers are probably a bit optimistic.

## What is in this folder

```
report/        report.pdf, its Markdown source, figures, results tables
video/         plan for the demo video
app.py         the Streamlit app
inference.py   the full pipeline: guardrail -> model -> SQL check -> run
text2sql_core.py   file import, schema reading, safe SQL execution
models/        phase04_qlora_v2/final_adapter (the model we use), phase03 adapter (v1)
data/          golden_test, synthetic train/validation, adversarial inputs, sql-create-context splits
databases/     HR demo database (SQLite + Excel), schema, data dictionary
outputs/       every evaluation result used in the report
notebooks/     the Colab notebook for data preparation and adapter v1
*.py           data building, training and evaluation scripts (listed below)
```

| Script | Purpose |
|---|---|
| `prepare_sql_dataset.py` | clean and split b-mc2/sql-create-context |
| `build_synthetic_dataset.py` | build our bilingual multi-table dataset |
| `train_qlora_v2.py` | train the final adapter |
| `evaluate_system.py` | evaluate a model alone or inside the full system |
| `evaluate_model.py` | the earlier evaluation script used for adapter v1 |
| `golden_error_analysis.py`, `metrics.py` | scoring and error labels |
| `check_overlap.py` | check that no test question is in the training data |
| `check_vram.py` | measure GPU memory and speed under an 8 GB or 4 GB limit |
| `make_results_tables.py` | build the tables and chart in the report |

## Download the final adapter

Download adapter_model.safetensors from the Hugging Face model repository linked in the final report. Save it under models/phase04_qlora_v2/final_adapter/ before launching the app or evaluating v2.

## Running it

You need Python 3.10 or newer and an NVIDIA GPU with at least 4 GB of memory.

```bash
python -m venv .venv
.venv\Scripts\activate                 # on Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu130   # use the CUDA build that matches your driver
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the base model from Hugging Face (about 3 GB). The HR demo database opens by default, and you can upload your own SQLite, Excel or CSV file from the sidebar. In the question box, press Ctrl+Enter before clicking the button.

If `bitsandbytes` does not work on your card, set `TEXT2SQL_FP16=1` before starting the app. It then loads the model in fp16 instead of 4-bit, which uses about 3.1 GB.

## Reproducing the numbers

```bash
python build_synthetic_dataset.py --train-variants 30
python train_qlora_v2.py
python evaluate_system.py --split synthetic_val --mode model --adapter models/phase04_qlora_v2/final_adapter --tag v2_ep2_model
python evaluate_system.py --split golden --mode model --tag base_model
python evaluate_system.py --split golden --mode model --adapter models/phase03_qlora_qwen25_1_5b/final_adapter --tag v1_model
python evaluate_system.py --split golden --mode model --adapter models/phase04_qlora_v2/final_adapter --tag v2_model
python evaluate_system.py --split golden --mode system --beams 4 --adapter models/phase04_qlora_v2/final_adapter --tag v2_system_k4
python evaluate_system.py --split adversarial --mode system --beams 4 --adapter models/phase04_qlora_v2/final_adapter --tag v2_system_k4
python check_vram.py --limit-gb 8
python check_vram.py --limit-gb 4
python make_results_tables.py
python report/build_report.py
```

Training took 23 minutes on an RTX 5070 Ti. The test set in `data/golden_test/` was only used for the final scores, never for training or for choosing settings.

## Data and licences

- b-mc2/sql-create-context, CC BY 4.0
- Qwen/Qwen2.5-1.5B-Instruct, Apache 2.0
- The synthetic dataset, the HR database and the test sets were made by the team.

## Safety

The app runs one read-only `SELECT` at a time, for at most 5 seconds and 200 rows. Requests to delete, change or add data are refused before the model sees them. It is a prototype for demo data, so do not connect it to a real database.
