import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc


# ============================================================
# Core metric computation
# ============================================================
def compute_all(gt, preds):
    tp = int(((gt == 1) & (preds == 1)).sum())
    fp = int(((gt == 0) & (preds == 1)).sum())
    fn = int(((gt == 1) & (preds == 0)).sum())
    tn = int(((gt == 0) & (preds == 0)).sum())
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "total": total,
        "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1": f1, "fpr": fpr,
    }


# ============================================================
# ROC computation
# ============================================================
def compute_roc(gt, scores):
     
    n_pos = int(gt.sum())
    n_neg = len(gt) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    fpr, tpr, thresholds = roc_curve(gt, scores)
    auc_score = auc(fpr, tpr)
    return {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
        "auc": float(auc_score),
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def save_roc_plot(roc_data, prefix, path, operating_point=None):
     
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fpr = roc_data["fpr"]
    tpr = roc_data["tpr"]
    auc_score = roc_data["auc"]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="steelblue", linewidth=2,
            label=f"ROC (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], "r--", linewidth=1, label="Random (AUC = 0.5)")

    if operating_point is not None:
        op_fpr, op_tpr = operating_point
        ax.scatter([op_fpr], [op_tpr], s=120, color="crimson", zorder=5,
                   edgecolors="black", linewidths=1.5,
                   label=f"Operating point\n(FPR={op_fpr:.3f}, TPR={op_tpr:.3f})")

    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title(f"ROC Curve — {prefix.upper()}", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved: {path}")


def save_roc_json(roc_data, prefix, path, operating_point=None):
    """
    Save ROC summary (AUC + operating point + metadata) as JSON.
    The full fpr/tpr arrays are NOT included (they are large);
    only the summary is kept.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": prefix,
        "auc": round(roc_data["auc"], 4),
        "n_positives": roc_data["n_pos"],
        "n_negatives": roc_data["n_neg"],
        "n_threshold_points": len(roc_data["fpr"]),
    }
    if operating_point is not None:
        payload["operating_point"] = {
            "fpr": round(operating_point[0], 4),
            "tpr": round(operating_point[1], 4),
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"  saved: {path}")


def save_roc_csv(roc_data, path):
    """Save full ROC curve (FPR, TPR, threshold) as CSV for reuse."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["fpr", "tpr", "threshold"])
        for fpr, tpr, thr in zip(roc_data["fpr"], roc_data["tpr"], roc_data["thresholds"]):
            writer.writerow([f"{fpr:.6f}", f"{tpr:.6f}", f"{thr:.6f}"])
    print(f"  saved: {path}")


# ============================================================
# Save helpers (existing)
# ============================================================
def save_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  saved: {path}")


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  saved: {path}")


def save_markdown(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    lines = ["# Model Evaluation Summary", ""]
    lines.append("| " + " | ".join(fieldnames) + " |")
    lines.append("|" + "|".join(["---"] * len(fieldnames)) + "|")
    for row in rows:
        vals = []
        for k in fieldnames:
            v = row[k]
            if v is None:
                v = "—"
            elif isinstance(v, float):
                v = f"{v:.4f}"
            vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  saved: {path}")


# ============================================================
# Per-dataset metrics (updated with ROC)
# ============================================================
def show(prefix, base_dir):
    """
    Compute and print metrics + ROC for one dataset.
    base_dir is the root 'out/' folder (contains iot/, metro/, pump/).
    Returns a dict row for aggregation, or None if no GT.
    """
    base = Path(base_dir) / prefix
    gt_path = base / "8_sequences" / prefix / f"{prefix}_seq_test_gt.npy"
    preds_path = base / "9_train" / f"{prefix}_test_preds.npy"
    errors_path = base / "9_train" / f"{prefix}_test_errors.npy"
    thr_path = base / "9_train" / f"{prefix}_threshold.json"

    if not (gt_path.exists() and preds_path.exists()):
        print(f"\n{prefix}: missing files, skip")
        return None

    gt = np.load(gt_path)
    preds = np.load(preds_path)
    errors = np.load(errors_path) if errors_path.exists() else np.array([])

    threshold = None
    if thr_path.exists():
        with open(thr_path, encoding="utf-8") as f:
            threshold = json.load(f).get("value")

    print(f"\n{'=' * 60}")
    print(f"  {prefix.upper()}")
    print(f"{'=' * 60}")
    if threshold is not None:
        print(f"  threshold     = {threshold:.6f}")
    print(f"  test size     = {len(gt)}")
    print(f"  gt positives  = {int(gt.sum())}  ({100 * gt.sum() / len(gt):.2f}%)")
    print(f"  predictions   = {int(preds.sum())}  ({100 * preds.sum() / len(preds):.2f}%)")
    if len(errors) > 0:
        print(f"  errors mean   = {errors.mean():.6f}")
        print(f"  errors median = {np.median(errors):.6f}")

    if gt.sum() == 0:
        print("\n  No ground truth positives. Cannot compute metrics.")
        return None

    m = compute_all(gt, preds)

    print("\n  --- Confusion matrix ---")
    print(f"                  Pred Normal   Pred Anomaly")
    print(f"  Actual Normal      TN={m['tn']:>6}      FP={m['fp']:>6}")
    print(f"  Actual Anomaly     FN={m['fn']:>6}      TP={m['tp']:>6}")

    print("\n  --- Metrics ---")
    print(f"  Accuracy   = {m['accuracy']:.4f}  ({100 * m['accuracy']:.2f}%)")
    print(f"  Precision  = {m['precision']:.4f}")
    print(f"  Recall     = {m['recall']:.4f}")
    print(f"  F1         = {m['f1']:.4f}")

    if m["accuracy"] >= 0.95:
        neg = m["tn"] + m["fp"]
        pos = m["tp"] + m["fn"]
        print(f"\n  NOTE: Accuracy {100 * m['accuracy']:.1f}% is inflated by class imbalance.")
        print(f"  {neg} normal vs {pos} anomalous. A 'predict all normal' model")
        print(f"  would score {100 * neg / m['total']:.1f}% accuracy with 0 recall.")
        print(f"  Use F1 ({m['f1']:.4f}) for balanced evaluation.")

    # ---- ROC analysis (on reconstruction errors, not binary preds) ----
    auc_score = None
    if len(errors) > 0:
        roc_data = compute_roc(gt, errors)
        if roc_data is not None:
            auc_score = roc_data["auc"]
            print(f"\n  --- ROC ---")
            print(f"  AUC        = {auc_score:.4f}")
            if auc_score < 0.6:
                print(f"  NOTE: AUC < 0.6 → weak separability. The model's reconstruction")
                print(f"  errors barely distinguish normal from anomalous sequences.")
            elif auc_score < 0.8:
                print(f"  NOTE: AUC between 0.6 and 0.8 → moderate separability.")
            else:
                print(f"  NOTE: AUC >= 0.8 → strong separability. Threshold tuning can help.")

            out_dir = base / "9_train"
            operating_point = (m["fpr"], m["recall"])
            save_roc_plot(roc_data, prefix, out_dir / f"{prefix}_roc.png",
                          operating_point=operating_point)
            save_roc_json(roc_data, prefix, out_dir / f"{prefix}_roc.json",
                          operating_point=operating_point)
            save_roc_csv(roc_data, out_dir / f"{prefix}_roc.csv")

    # ---- Save metrics row ----
    row = {
        "dataset": prefix,
        "threshold": round(float(threshold), 6) if threshold is not None else None,
        "test_size": m["total"],
        "gt_positives": int(gt.sum()),
        "predictions": int(preds.sum()),
        "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
        "accuracy": round(m["accuracy"], 4),
        "precision": round(m["precision"], 4),
        "recall": round(m["recall"], 4),
        "f1": round(m["f1"], 4),
        "auc": round(auc_score, 4) if auc_score is not None else None,
    }

    out_dir = base / "9_train"
    save_csv([row], out_dir / f"{prefix}_metrics.csv")
    save_json(row, out_dir / f"{prefix}_metrics.json")

    return row


# ============================================================
# Stage 2 compatible entry point (per config)
# ============================================================
def run_metrics(config_path: str) -> dict:
    """
    Pipeline entry point. Reads config, computes metrics for that
    dataset, saves per-dataset files, and returns the row dict.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    prefix = cfg["name"].lower()
    work_dir = Path(cfg.get("work_dir", f"out/{prefix}"))
    if not work_dir.is_absolute():
        work_dir = project_root / work_dir
    base_dir = work_dir.parent

    return show(prefix, str(base_dir))


# ============================================================
# Aggregate summary (once, after all datasets)
# ============================================================
def run_aggregate(base_dir: str = "out") -> None:
    """
    Compute metrics for all datasets and save combined summary files.
    Call this once at the end of the pipeline.
    """
    base = Path(base_dir)
    if not base.is_absolute():
        project_root = Path(__file__).resolve().parent.parent.parent
        base = project_root / base

    rows = []
    for prefix in ["iot", "pump", "metro"]:
        if not (base / prefix).exists():
            continue
        row = show(prefix, str(base))
        if row:
            rows.append(row)

    if not rows:
        print("\n  No datasets to aggregate.")
        return

    save_csv(rows, base / "metrics_summary.csv")
    save_json(rows, base / "metrics_summary.json")
    save_markdown(rows, base / "metrics_summary.md")

    print(f"\n{'=' * 60}")
    print("  AGGREGATE SUMMARY")
    print(f"{'=' * 60}")
    for r in rows:
        auc_str = f"{r['auc']:.4f}" if r.get("auc") is not None else "—"
        print(f"  {r['dataset']:>8}: F1={r['f1']:.4f}  P={r['precision']:.4f}  "
              f"R={r['recall']:.4f}  AUC={auc_str}")


# ============================================================
# Standalone entry
# ============================================================
if __name__ == "__main__":
    run_aggregate()