import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_SPLIT = {
    "mode": "events",
    "test_events": 2,
    "lead_hours": 24,
    "val_ratio": 0.15,
    "gap_windows": 2,
    "test_ratio": 0.15,
    "train_ratio": 0.70,
}


def build_windows(df, ts_col):
    g = df.groupby("window_id", sort=False)
    w = pd.DataFrame({
        "start": g.apply(lambda x: x.index.min(), include_groups=False),
        "end": g.apply(lambda x: x.index.max(), include_groups=False),
        "ts": g[ts_col].min(),
        "has_gt": g["_gt"].max().astype(int),
    }).reset_index()
    w = w.sort_values("start").reset_index(drop=True)
    if not (w["start"].iloc[1:].values > w["end"].iloc[:-1].values).all():
        raise ValueError("window_id values are not contiguous blocks in time order")
    return w


def window_id_is_valid(df, ts_col, window_seconds):
    wid = df["window_id"].values
    if (np.diff(wid) < 0).any():
        return False
    g = df.groupby("window_id", sort=False)[ts_col]
    span = (g.max() - g.min()).dt.total_seconds()
    return bool((span <= window_seconds * 1.5).all())


def rebuild_window_id(df, ts_col, seg_col, window_seconds):
    t0 = df.groupby(seg_col)[ts_col].transform("min")
    bucket = ((df[ts_col] - t0).dt.total_seconds() // window_seconds).astype(int)
    key = df[seg_col].astype(str) + "_" + bucket.astype(str)
    return pd.factorize(key)[0] + 1


def failure_starts(df, ts_col):
    gt = df["_gt"].values
    rising = np.where((gt[1:] == 1) & (gt[:-1] == 0))[0] + 1
    if gt[0] == 1:
        rising = np.r_[0, rising]
    return df[ts_col].iloc[rising].tolist()


def apply_rules(df, rules):
    gt = pd.Series(0, index=df.index, dtype=int)
    for col, rng in rules.items():
        if col not in df.columns:
            continue
        if "min" in rng:
            gt = gt | (df[col] < rng["min"]).astype(int)
        if "max" in rng:
            gt = gt | (df[col] > rng["max"]).astype(int)
    return gt


def _process_split_dataset(data_path, cfg, out_dir, prefix):
    sp = {**DEFAULT_SPLIT, **cfg.get("split", {})}
    ts_col = cfg.get("timestamp_col", cfg.get("timestamp_column", "timestamp"))
    seg_col = cfg.get("segment_col", "segment")
    gt_mode = cfg.get("gt_mode", "none")
    gt_col = cfg.get("gt_col", "ground_truth")
    label_raw = cfg.get("label_col_raw")

    df = pd.read_csv(data_path)
    df = df.drop(columns=[c for c in cfg.get("drop_columns", []) if c in df.columns])
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    if df[ts_col].isna().any():
        raise ValueError("unparseable timestamps found")
    df = df.sort_values(ts_col, kind="stable").reset_index(drop=True)

    win_s = cfg.get("window_seconds", 180)
    rebuilt = False
    if "window_id" not in df.columns or not window_id_is_valid(df, ts_col, win_s):
        logger.warning(f"[{prefix.upper()}] window_id missing/invalid -> rebuilt from {seg_col} + {win_s}s buckets")
        df["window_id"] = rebuild_window_id(df, ts_col, seg_col, win_s)
        rebuilt = True

    # Ground truth per mode
    if "rules" in cfg and cfg["rules"]:
        df["_gt"] = apply_rules(df, cfg.get("rules", {}))
        has_gt = True
    elif gt_mode == "rules":
        df["_gt"] = apply_rules(df, cfg.get("rules", {}))
        has_gt = True
    elif gt_mode == "column" and gt_col in df.columns:
        df["_gt"] = df[gt_col].astype(int)
        has_gt = True
    elif gt_mode == "intervals" and gt_col in df.columns:
        df["_gt"] = df[gt_col].astype(int)
        has_gt = True
    elif gt_mode == "intervals":
        df["_gt"] = apply_rules(df, cfg.get("rules", {}))
        has_gt = True
    else:
        df["_gt"] = 0
        has_gt = False
    logger.info(f"[{prefix.upper()}] rows={len(df)} has_ground_truth={has_gt} gt_rows={int(df['_gt'].sum())}")

    o = Path(out_dir) / prefix
    o.mkdir(parents=True, exist_ok=True)

    # Non-features / features
    meta_cols = [c for c in [ts_col, seg_col, "window_id", gt_col, label_raw] if c and c in df.columns]
    non_feat = set(meta_cols) | set(cfg.get("exclude_cols", [])) | set(cfg.get("protect_cols", [])) | {"_gt"}
    cand = [c for c in df.select_dtypes(include="number").columns if c not in non_feat]

    # Windows and split
    w = build_windows(df, ts_col)
    seg_map = df.drop_duplicates("window_id").set_index("window_id")[seg_col]
    w["segment"] = w["window_id"].map(seg_map)
    n_w = len(w)
    gap = int(sp["gap_windows"])
    events = failure_starts(df, ts_col) if has_gt else []
    split_mode = sp.get("mode", "events")

    if split_mode == "segments":
        seg_first = df.groupby(seg_col)[ts_col].min().sort_values()
        segments = seg_first.index.tolist()
        n_seg = len(segments)
        tr_cut = max(1, int(round(n_seg * sp.get("train_ratio", 0.70))))
        va_cut = max(tr_cut + 1, int(round(n_seg * (sp.get("train_ratio", 0.70) + sp.get("val_ratio", 0.15)))))
        train_segs = set(segments[:tr_cut])
        val_segs = set(segments[tr_cut:va_cut])
        test_segs = set(segments[va_cut:])

        def _span(segs):
            ww = w[w["segment"].isin(segs)]
            return (0, 0) if len(ww) == 0 else (int(ww.index.min()), int(ww.index.max() + 1))

        tr_a, tr_b = _span(train_segs)
        va_a, va_b = _span(val_segs)
        te_a, te_b = _span(test_segs)
        idx = {"train": (tr_a, tr_b), "val": (va_a, va_b), "test": (te_a, te_b)}

    elif split_mode == "ratio":
        test_w = int(n_w * (1 - sp["test_ratio"]))
        val_end = test_w - gap
        val_len = int(round(sp["val_ratio"] * n_w))
        val_start = val_end - val_len
        train_end = val_start - gap
        if train_end <= 0:
            raise ValueError(
                f"Not enough windows for Train (n_w={n_w}); "
                f"reduce gap_windows or val_ratio"
            )
        idx = {"train": (0, train_end), "val": (val_start, val_end), "test": (test_w, n_w)}

    else:  # events
        if has_gt and len(events) >= 1:
            k = min(int(sp["test_events"]), len(events))
            t0 = events[-k] - pd.Timedelta(hours=sp["lead_hours"])
            test_w = int(np.searchsorted(w["ts"].values, np.datetime64(t0), side="right") - 1)
            test_w = max(test_w, 0)
        else:
            test_w = int(n_w * (1 - sp["test_ratio"]))
        val_end = test_w - gap
        val_len = int(round(sp["val_ratio"] * n_w))
        val_start = val_end - val_len
        train_end = val_start - gap
        if train_end <= 0:
            logger.warning(
                f"[{prefix.upper()}] events split gave train_end={train_end}; "
                f"falling back to ratio mode"
            )
            test_w = int(n_w * (1 - sp["test_ratio"]))
            val_end = test_w - gap
            val_len = int(round(sp["val_ratio"] * n_w))
            val_start = val_end - val_len
            train_end = val_start - gap
            if train_end <= 0:
                raise ValueError(
                    f"Not enough windows for Train (n_w={n_w}); "
                    f"reduce gap_windows or val_ratio"
                )
        idx = {"train": (0, train_end), "val": (val_start, val_end), "test": (test_w, n_w)}

    # Build parts
    parts = {}
    for name, (a, b) in idx.items():
        ww = w.iloc[a:b]
        if name != "test":
            ww = ww[ww["has_gt"] == 0]
        ids = set(ww["window_id"])
        parts[name] = df[df["window_id"].isin(ids)].copy()

    if len(parts["train"]) == 0:
        raise ValueError("train split is empty after removing windows with gt")
    if len(parts["test"]) == 0:
        raise ValueError("test split is empty")

    # Drop constant features in Train
    train = parts["train"]
    const = [c for c in cand if train[c].nunique(dropna=True) <= 1]
    features = [c for c in cand if c not in const]
    mu = train[features].mean()
    sd = train[features].std(ddof=0).replace(0, 1.0)

    # Save
    for name, p in parts.items():
        p_out = p.drop(columns=["_gt"]).copy()
        p_out["ground_truth"] = p["_gt"].values

        m = [c for c in meta_cols if c in p_out.columns]
        if "ground_truth" not in m:
            m.append("ground_truth")

        p_out[[ts_col] + features + [c for c in m if c != ts_col]].to_csv(
            o / f"{prefix}_{name}.csv", index=False)
        ((p_out[features] - mu) / sd).to_csv(
            o / f"{prefix}_X_{name}.csv", index=False)
        p_out[m].to_csv(
            o / f"{prefix}_meta_{name}.csv", index=False)
        p[["_gt"]].rename(columns={"_gt": "y"}).to_csv(
            o / f"{prefix}_y_{name}.csv", index=False)

        n_pos = int(p["_gt"].sum())
        logger.info(
            f"[{prefix.upper()}] {name:5s}: rows={len(p)} y_pos={n_pos} "
            f"windows={p['window_id'].nunique()}"
        )

    with open(o / f"{prefix}_scaler.json", "w") as f:
        json.dump({"fit_on": "train", "mean": mu.to_dict(), "std": sd.to_dict()}, f, indent=2)
    with open(o / f"{prefix}_features.json", "w") as f:
        json.dump(features, f, indent=2)

    logger.info(f"[{prefix.upper()}] Data split completed. Saved to {o}")


def run_split(config_path: str) -> Path:
    """
    Splits the validated data into train/val/test sets.
    Reads from 5_validated, writes to 7_split.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    dataset_name = cfg.get("name", "").lower()
    work_dir = project_root / cfg.get("work_dir", f"out/{dataset_name}")

    input_path = work_dir / "5_validated" / "validated_windowed.csv"
    output_dir = work_dir / "7_split"

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    logger.info(f"[{dataset_name.upper()}] Running Data Splitting...")
    _process_split_dataset(str(input_path), cfg, str(output_dir), dataset_name)

    return output_dir


# ==========================================
# TEST BLOCK
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    for config_name in ["iot.json", "metro.json", "pump.json"]:
        try:
            run_split(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Split failed: {exc}")