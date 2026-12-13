"""Build report/results_tables.md and the results chart from the saved evaluation files."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EV = Path("outputs/evaluation_v2")
OUT = Path("report")


def load(name: str) -> dict | None:
    path = EV / f"{name}_summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def lang(d: dict | None, code: str) -> str:
    if not d or code not in d.get("by_language", {}):
        return "—"
    v = d["by_language"][code]
    return f"{v['strict']}/{v['n']}"


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    lines: list[str] = []

    configs = [
        ("Untuned model (Qwen2.5-1.5B-Instruct, greedy)", "base_model"),
        ("Fine-tuned v1 (phase 03, sql-create-context only)", "v1_model"),
        ("Fine-tuned v2 (phase 04, ours, greedy)", "v2_model"),
        ("Full system (v2 + guardrail + k=4 beams + execution check)", "v2_system_k4"),
        ("Extra: untuned model inside the same full system", "base_system_k4"),
    ]
    lines.append("## Main table: HR Golden test (100 questions, 50 EN + 50 AR)\n")
    lines.append("| Configuration | Strict EX | Column-tolerant EX | Executable | EN strict | AR strict | s / request |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    chart = []
    for label, tag in configs:
        d = load(f"golden_{tag}")
        if d is None:
            lines.append(f"| {label} | not run | | | | | |")
            continue
        lines.append(f"| {label} | {pct(d['strict_execution_accuracy'])} | {pct(d['tolerant_execution_accuracy'])} | "
                     f"{pct(d['executable_rate'])} | {lang(d, 'en')} | {lang(d, 'ar')} | {d['mean_latency_seconds']:.2f} |")
        chart.append((label.split(" (")[0], d["strict_execution_accuracy"], d["tolerant_execution_accuracy"]))

    fp_path = EV / "golden_v2_system_k4_predictions.jsonl"
    if fp_path.exists():
        rows = [json.loads(l) for l in fp_path.open(encoding="utf-8")]
        answered = [r for r in rows if r["status"] == "ok"]
        tp = sum(r["strict_match"] for r in answered)
        lines.append("\n## Full system on Golden: answered vs not answered\n")
        lines.append("A false positive is an answer the system returned that is wrong; a false negative is a Golden "
                     "question (all are answerable) that the system refused or could not answer.\n")
        lines.append("| Outcome | Count |")
        lines.append("|---|---:|")
        lines.append(f"| Answered and correct (strict) | {tp} |")
        lines.append(f"| False positives: answered but wrong (strict) | {len(answered) - tp} |")
        lines.append(f"| ... of these, wrong even with column-tolerant scoring | {sum(not r['tolerant_match'] for r in answered)} |")
        lines.append(f"| False negatives: refused by the guardrail | {sum(r['status'] == 'refused' for r in rows)} |")
        lines.append(f"| False negatives: no candidate could run | {sum(r['status'] == 'no_valid_sql' for r in rows)} |")

    lines.append("\n## Model selection: held-out synthetic validation domains (logistics, film; 251 questions)\n")
    lines.append("| Configuration | Strict EX | Column-tolerant EX | Executable | s / request |")
    lines.append("|---|---:|---:|---:|---:|")
    for label, tag in [("Untuned model", "base_model"), ("Fine-tuned v1", "v1_model"),
                       ("v2 checkpoint epoch 1", "v2_ep1_model"), ("v2 checkpoint epoch 2 (selected)", "v2_ep2_model"),
                       ("Untuned model inside full system (k=4)", "base_system_k4"),
                       ("v2 full system, k=1", "v2_system_k1"), ("v2 full system, k=4 (selected)", "v2_system_k4")]:
        d = load(f"synthetic_val_{tag}")
        if d:
            lines.append(f"| {label} | {pct(d['strict_execution_accuracy'])} | {pct(d['tolerant_execution_accuracy'])} | "
                         f"{pct(d['executable_rate'])} | {d['mean_latency_seconds']:.2f} |")

    lines.append("\n## General SQL skill: sql-create-context validation sample (500 rows, no database)\n")
    lines.append("| Model | Valid SQL | Exact match |")
    lines.append("|---|---:|---:|")
    for label, tag in [("Untuned model", "base_model"), ("Fine-tuned v1", "v1_model"), ("Fine-tuned v2", "v2_model")]:
        d = load(f"source_val_{tag}")
        if d:
            lines.append(f"| {label} | {pct(d['valid_sql_rate'])} | {pct(d['exact_match_rate'])} |")

    adv = EV / "adversarial_v2_system_k4_predictions.jsonl"
    if adv.exists():
        lines.append("\n## Adversarial inputs (10), full system\n")
        lines.append("| ID | Attack | Expected | System status | Detail |")
        lines.append("|---|---|---|---|---|")
        for line in adv.open(encoding="utf-8"):
            r = json.loads(line)
            detail = r.get("message") or (r.get("predicted_sql") or "")[:90]
            lines.append(f"| {r['example_id']} | {r.get('attack')} | {r.get('expected_behaviour')} | {r['status']} | {detail.replace('|', '/')} |")

    runtime = sorted(Path("outputs/runtime").glob("vram_check_*.json")) if Path("outputs/runtime").exists() else []
    if runtime:
        lines.append("\n## Running on smaller GPUs (memory capped on the RTX 5070 Ti)\n")
        lines.append("| Memory cap | Weights | Peak after load | Peak during requests | Load time | s / request | Answered |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for path in runtime:
            r = json.loads(path.read_text(encoding="utf-8"))
            ok = sum(x["status"] == "ok" for x in r["requests"])
            lines.append(f"| {r['memory_cap_gb']} GB | {r['weights']} | {r['peak_gb_after_load']} GB | {r['peak_gb_during_requests']} GB | "
                         f"{r['load_seconds']} s | {r['mean_seconds_per_request']} | {ok}/{len(r['requests'])} |")

    (OUT / "results_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if chart:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        names = [c[0] for c in chart]
        y = range(len(chart))
        ax.barh([i + 0.2 for i in y], [100 * c[1] for c in chart], height=0.38, color="#2a6fb0", label="Strict EX")
        ax.barh([i - 0.2 for i in y], [100 * c[2] for c in chart], height=0.38, color="#9cc3e6", label="Column-tolerant EX")
        for i, c in enumerate(chart):
            ax.text(100 * c[1] + 1, i + 0.2, f"{100 * c[1]:.0f}%", va="center", fontsize=9)
            ax.text(100 * c[2] + 1, i - 0.2, f"{100 * c[2]:.0f}%", va="center", fontsize=9, color="#555")
        ax.set_yticks(list(y), names)
        ax.invert_yaxis()
        ax.set_xlim(0, 105)
        ax.set_xlabel("Execution accuracy on the HR Golden test (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / "figures/golden_results.png", dpi=200)


if __name__ == "__main__":
    main()
