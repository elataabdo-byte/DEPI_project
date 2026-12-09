import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def load_json(path):
    """Read a JSON file and return its parsed contents."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_sequences(
    x_df,
    meta_df,
    feature_cols,
    seq_len,
    stride,
    seg_col="segment",
    gt_col="ground_truth",
    ignore_segment=False,
):
    """
    Build sliding-window sequences that never cross segment boundaries.
    """
    df = meta_df.copy()
    for col in feature_cols:
        df[col] = x_df[col].values

    if ignore_segment or seg_col not in df.columns:
        groups = [(None, df)]
    else:
        groups = df.groupby(seg_col, sort=False)

    x_list, gt_list, wid_list = [], [], []
    skipped_segments = 0

    for _, group in groups:
        group = group.reset_index(drop=True)
        features = group[feature_cols].values.astype(np.float32)
        n_rows = len(features)

        if n_rows < seq_len:
            skipped_segments += 1
            continue

        for start in range(0, n_rows - seq_len + 1, stride):
            end = start + seq_len
            x_list.append(features[start:end])

            if gt_col in group.columns:
                gt_value = int(group[gt_col].iloc[start:end].max())
            else:
                gt_value = 0
            gt_list.append(gt_value)

            if "window_id" in group.columns:
                wid_value = int(group["window_id"].iloc[start])
            else:
                wid_value = -1
            wid_list.append(wid_value)

    if not x_list:
        return None, None, None, skipped_segments

    return (
        np.stack(x_list).astype(np.float32),
        np.array(gt_list, dtype=np.int32),
        np.array(wid_list, dtype=np.int64),
        skipped_segments,
    )


def run_sequences(config_path: str) -> Path:
    """
    Builds sequences for LSTM-Autoencoder training.
    Reads from 7_split, writes to 8_sequences.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    dataset_name = cfg.get("name", "").lower()
    work_dir = project_root / cfg.get("work_dir", f"out/{dataset_name}")
    
    # مسارات القراءة والكتابة
    data_dir = work_dir / "7_split" / dataset_name
    out_dir = work_dir / "8_sequences" / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # قيم افتراضية للـ Sequence
    seq_len = int(cfg.get("seq_len", 60))
    stride = int(cfg.get("stride", seq_len))
    ignore_segment = bool(cfg.get("ignore_segment", False))

    logger.info(f"[{dataset_name.upper()}] Building Sequences (seq_len={seq_len}, stride={stride})...")

    features_path = data_dir / f"{dataset_name}_features.json"
    if not features_path.exists():
        raise FileNotFoundError(f"Features file not found: {features_path}")

    feature_cols = load_json(features_path)
    logger.info(f"[{dataset_name.upper()}] Loaded {len(feature_cols)} features.")

    for split in SPLITS:
        x_path = data_dir / f"{dataset_name}_X_{split}.csv"
        meta_path = data_dir / f"{dataset_name}_meta_{split}.csv"

        if not (x_path.exists() and meta_path.exists()):
            logger.warning(f"[{dataset_name.upper()}] SKIP {split}: missing input files")
            continue

        x_df = pd.read_csv(x_path)
        meta_df = pd.read_csv(meta_path)

        if len(x_df) != len(meta_df):
            logger.error(f"[{dataset_name.upper()}] {split}: X={len(x_df)} meta={len(meta_df)} mismatch")
            continue

        sequences, gt, wid, skipped_segments = build_sequences(
            x_df,
            meta_df,
            feature_cols,
            seq_len,
            stride,
            seg_col="segment",
            gt_col="ground_truth",
            ignore_segment=ignore_segment,
        )

        if sequences is None:
            logger.warning(f"[{dataset_name.upper()}] {split}: no sequences (all segments < {seq_len})")
            continue

        np.save(out_dir / f"{dataset_name}_seq_{split}.npy", sequences)
        np.save(out_dir / f"{dataset_name}_seq_{split}_gt.npy", gt)
        np.save(out_dir / f"{dataset_name}_seq_{split}_wid.npy", wid)

        anomalies = int(gt.sum())
        total = len(gt)
        ratio = 100.0 * anomalies / max(total, 1)
        logger.info(
            f"[{dataset_name.upper()}] {split:5s}: X={sequences.shape}  "
            f"anomalies={anomalies}/{total} ({ratio:.1f}%)  "
            f"skipped_segments={skipped_segments}"
        )

    logger.info(f"[{dataset_name.upper()}] Sequence building completed. Saved to {out_dir}")
    return out_dir


# ==========================================
# TEST BLOCK (Runs only when clicking Play)
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s"
    )
    
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    for config_name in ["iot.json", "metro.json", "pump.json"]:
        try:
            run_sequences(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Sequence building failed: {exc}")