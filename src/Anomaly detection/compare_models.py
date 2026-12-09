"""
compare_models.py
=================

Side-by-side comparison of the LSTM and GRU autoencoders trained on
the same datasets with identical hyperparameters.

The script reads both reports from `out/{prefix}/9_train/` and prints
a comparison table with per-dataset deltas (GRU - LSTM).

It also recomputes AUC from the saved test errors, so the comparison
uses the full probability scores (not just the binary predictions).

Reads
-----
    out/{prefix}/9_train/{prefix}_report.json           (LSTM)
    out/{prefix}/9_train/{prefix}_gru_report.json       (GRU)
    out/{prefix}/9_train/{prefix}_test_errors.npy       (LSTM, for AUC)
    out/{prefix}/9_train/{prefix}_gru_test_errors.npy   (GRU,  for AUC)
    out/{prefix}/8_sequences/{prefix}/{prefix}_seq_test_gt.npy

Writes
------
    out/lstm_vs_gru_comparison.csv
    out/lstm_vs_gru_comparison.json
    out/lstm_vs_gru_comparison.md
"""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve, auc


# ============================================================
# Loading helpers
# ============================================================
def load_json(path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def compute_auc(gt_path, errors_path):
    """Compute ROC-AUC from ground truth and continuous error scores."""
    if not (gt_path.exists() and errors_path.exists()):
        return None
    gt = np.load(gt_path)
    errors = np.load(errors_path)
    if gt.sum() == 0 or gt.sum() == len(gt):
        return None
    fpr, tpr, _ = roc_curve(gt, errors)
    return float(auc(fpr, tpr))


# ============================================================
# Data collection
# ============================================================
def collect_rows(base_dir: Path):
    """Gather one row per (dataset, model) pair."""
    rows = []
    for prefix in ["iot", "pump", "metro"]:
        gt_path = base_dir / prefix / "8_sequences" / prefix / f"{prefix}_seq_test_gt.npy"
        for model_type, suffix in [("LSTM", ""), ("GRU", "_gru")]:
            report_path = base_dir / prefix / "9_train" / f"{prefix}{suffix}_report.json"
            errors_path = base_dir / prefix / "9_train" / f"{prefix}{suffix}_test_errors.npy"

            report = load_json(report_path)
            if report is None or "metrics" not in report:
                continue

            m = report["metrics"]
            auc_score = compute_auc(gt_path, errors_path)

            rows.append({
                "dataset": prefix,
                "model": model_type,
                "f1": m["f1"],
                "precision": m["precision"],
                "recall": m["recall"],
                "accuracy": m["accuracy"],
                "auc": round(auc_score, 4) if auc_score is not None else None,
                "best_epoch": report["training"]["best_epoch"],
                "val_loss": round(report["training"]["best_val_loss"], 4),
            })
    return rows


# ============================================================
# Rendering
# ============================================================
def print_table(rows):
    print(
        f"\n{'Dataset':<8} {'Model':<6} {'F1':>8} {'Precision':>10} {'Recall':>8} "
        f"{'Accuracy':>10} {'AUC':>8} {'Epoch':>7} {'ValLoss':>9}"
    )
    print("-" * 88)
    for r in rows:
        auc_str = f"{r['auc']:.4f}" if r["auc"] is not None else "—"
        print(
            f"{r['dataset']:<8} {r['model']:<6} {r['f1']:>8.4f} "
            f"{r['precision']:>10.4f} {r['recall']:>8.4f} {r['accuracy']:>10.4f} "
            f"{auc_str:>8} {r['best_epoch']:>7} {r['val_loss']:>9.4f}"
        )


def print_deltas(rows):
    """Print GRU - LSTM deltas per dataset."""
    grouped = {}
    for r in rows:
        grouped.setdefault(r["dataset"], {})[r["model"]] = r

    print(
        f"\n{'Dataset':<8} {'dF1':>10} {'dPrecision':>14} "
        f"{'dRecall':>12} {'dAUC':>10} {'Verdict':>12}"
    )
    print("-" * 70)
    for dataset, models in grouped.items():
        if "LSTM" not in models or "GRU" not in models:
            continue
        lstm = models["LSTM"]
        gru = models["GRU"]
        d_f1 = gru["f1"] - lstm["f1"]
        d_p = gru["precision"] - lstm["precision"]
        d_r = gru["recall"] - lstm["recall"]
        d_auc = (gru["auc"] or 0) - (lstm["auc"] or 0)

        if abs(d_f1) < 0.02:
            verdict = "tie"
        elif d_f1 > 0:
            verdict = "GRU wins"
        else:
            verdict = "LSTM wins"

        print(
            f"{dataset:<8} {d_f1:>+10.4f} {d_p:>+14.4f} "
            f"{d_r:>+12.4f} {d_auc:>+10.4f} {verdict:>12}"
        )


# ============================================================
# Persistence
# ============================================================
def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  saved: {path}")


def save_json(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"  saved: {path}")


def save_markdown(rows, path):
    fields = list(rows[0].keys())
    lines = ["# LSTM vs GRU - Model Comparison", ""]
    lines.append("| " + " | ".join(fields) + " |")
    lines.append("|" + "|".join(["---"] * len(fields)) + "|")
    for r in rows:
        vals = [str(r[f]) if r[f] is not None else "—" for f in fields]
        lines.append("| " + " | ".join(vals) + " |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  saved: {path}")


# ============================================================
# Entry point
# ============================================================
def main():
    base_dir = Path("out")
    rows = collect_rows(base_dir)

    if not rows:
        print("No reports found. Train LSTM and GRU first.")
        return

    print_table(rows)
    print_deltas(rows)

    save_csv(rows, base_dir / "lstm_vs_gru_comparison.csv")
    save_json(rows, base_dir / "lstm_vs_gru_comparison.json")
    save_markdown(rows, base_dir / "lstm_vs_gru_comparison.md")


if __name__ == "__main__":
    main()