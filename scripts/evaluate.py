"""Evaluate the LLM pipeline against hand-labelled sample calls.

Usage: python scripts/evaluate.py
Output: printed metrics + results/eval_report.md

Metrics
- intent accuracy
- promise-to-pay date accuracy (exact match, incl. correctly predicting "no date")
- promise amount accuracy (exact match, incl. "no amount")
- compliance flag precision / recall
"""

import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.pipeline import get_client, process_call  # noqa: E402


def compute_metrics(rows: list[dict]) -> dict:
    n = len(rows)
    intent_ok = sum(r["pred"]["intent"] == r["label"]["intent"] for r in rows)
    date_ok = sum(r["pred"]["promised_date"] == r["label"]["promised_date"] for r in rows)
    amt_ok = sum(
        (r["pred"]["promised_amount"] or None) == (r["label"]["promised_amount"] or None)
        for r in rows
    )
    tp = sum(r["pred"]["compliance_flag"] and r["label"]["compliance_flag"] for r in rows)
    fp = sum(r["pred"]["compliance_flag"] and not r["label"]["compliance_flag"] for r in rows)
    fn = sum(not r["pred"]["compliance_flag"] and r["label"]["compliance_flag"] for r in rows)
    return {
        "n_calls": n,
        "intent_accuracy": intent_ok / n,
        "date_accuracy": date_ok / n,
        "amount_accuracy": amt_ok / n,
        "compliance_precision": tp / (tp + fp) if tp + fp else 1.0,
        "compliance_recall": tp / (tp + fn) if tp + fn else 1.0,
    }


def main():
    client = get_client()
    calls = json.loads((ROOT / "data" / "sample_calls.json").read_text(encoding="utf-8"))
    rows, latencies = [], []
    for call in calls:
        start = time.perf_counter()
        analysis, _ = process_call(
            call["transcript"], client, date.fromisoformat(call["call_date"])
        )
        latencies.append(time.perf_counter() - start)
        pred = analysis.model_dump(mode="json")
        rows.append({"id": call["id"], "label": call["label"], "pred": pred})
        mark = "✓" if pred["intent"] == call["label"]["intent"] else "✗"
        print(f"{call['id']}: {mark} intent={pred['intent']} date={pred['promised_date']} "
              f"flag={pred['compliance_flag']}")

    m = compute_metrics(rows)
    m["avg_latency_s"] = sum(latencies) / len(latencies)

    print("\n== Results ==")
    for k, v in m.items():
        print(f"{k:22s} {v:.2f}" if isinstance(v, float) else f"{k:22s} {v}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    report = ["# Evaluation report", "", "| Metric | Value |", "|---|---|"]
    report += [f"| {k} | {v:.2f} |" if isinstance(v, float) else f"| {k} | {v} |"
               for k, v in m.items()]
    report += ["", "## Per-call predictions", "", "| Call | Label intent | Predicted | "
               "Label date | Predicted date | Label flag | Predicted flag |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        report.append(
            f"| {r['id']} | {r['label']['intent']} | {r['pred']['intent']} | "
            f"{r['label']['promised_date']} | {r['pred']['promised_date']} | "
            f"{r['label']['compliance_flag']} | {r['pred']['compliance_flag']} |"
        )
    (out / "eval_report.md").write_text("\n".join(report), encoding="utf-8")
    (out / "predictions.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved results/eval_report.md")


if __name__ == "__main__":
    main()
