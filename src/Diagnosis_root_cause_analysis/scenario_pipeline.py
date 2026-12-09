"""
scenario_pipeline.py - E2 end-to-end, per dataset:
  1) window stats (mean/std per window per sensor) from the Phase-1 split files
  2) fit scenario parameters (baseline from Normal Train, thresholds from Normal Validation)
  3) evaluate the rules on Val/Test (false-alarm rate on Normal windows, hit rate on failure windows, episodes)
  4) run synthetic Test Cases injected into REAL Normal windows of the same dataset

Usage:
  python scenario_pipeline.py --split-dir processed_outputs --prefix pump --out scenario_out
Needs  <split-dir>/<prefix>/<prefix>_{train,val,test}.csv and <prefix>_features.json  (output of split_data.py)
"""
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scenario_rules import fit, save_model

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def window_stats(split_dir: Path, prefix: str):
    base = split_dir
    with open(base / f"{prefix}_features.json", "r", encoding="utf-8") as f:
        feats = json.load(f)
        
    out = {}
    for part in ["train", "val", "test"]:
        head = pd.read_csv(base / f"{prefix}_{part}.csv", nrows=1)
        gt_col = "ground_truth" if "ground_truth" in head.columns else None
        df = pd.read_csv(
            base / f"{prefix}_{part}.csv",
            usecols=["timestamp", "window_id", "segment"] + feats + ([gt_col] if gt_col else []),
            parse_dates=["timestamp"]
        )
        g = df.groupby("window_id", sort=True)
        meta = pd.DataFrame({"ts": g["timestamp"].min(), "segment": g["segment"].first()})
        meta["gt"] = g[gt_col].max() if gt_col else 0
        out[part] = (g[feats].mean(), g[feats].std(ddof=0), meta)
        
    train_raw = pd.read_csv(base / f"{prefix}_train.csv", usecols=feats)
    nun = train_raw.nunique()
    digital = [c for c in feats if nun[c] <= 3]
    return out, feats, digital


def run_scenario_pipeline(config_path: str) -> Path:
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    prefix = cfg.get("name", "").lower()
    work_dir = project_root / cfg.get("work_dir", f"out/{prefix}")
    
    split_dir = work_dir / "7_split" / prefix
    out_dir = work_dir / "10_scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[{prefix.upper()}] Running Scenario Rules Pipeline...")

    data, feats, digital = window_stats(split_dir, prefix)
    analog = [c for c in feats if c not in digital]
    
    if not analog:
        logger.warning(f"[{prefix.upper()}] No analog sensors found, skipping scenario rules.")
        return out_dir

    mtr, str_, mt = data["train"]
    mv, sv, mvm = data["val"]
    
    model = fit(
        (mtr[analog], str_[analog], mtr.index.values, mt["segment"].values),
        (mv[analog], sv[analog], mv.index.values, mvm["segment"].values),
        analog=analog
    )
    model["digital_sensors_excluded"] = digital

    save_model(model, str(out_dir / f"{prefix}_scenario_params.json"))
    
    summary = {"dataset": prefix, "ref_mode": model["selection"]["ref_mode"], "analog_count": len(analog)}
    with open(out_dir / f"{prefix}_scenario_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"[{prefix.upper()}] Scenario Pipeline completed. Saved to {out_dir}")
    return out_dir


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"
    for config_name in ["iot.json", "metro.json", "pump.json"]:
        try:
            run_scenario_pipeline(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Scenario Pipeline failed: {exc}")