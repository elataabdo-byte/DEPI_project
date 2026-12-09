import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_size, latent_dim, num_layers=1):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True)
        self.enc_fc = nn.Linear(hidden_size, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, hidden_size)
        self.decoder = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.out_fc = nn.Linear(hidden_size, n_features)

    def forward(self, x):
        B, T, _ = x.size()
        _, (h, _) = self.encoder(x)
        z = self.enc_fc(h[-1])
        h_dec = self.dec_fc(z)
        dec_in = h_dec.unsqueeze(1).repeat(1, T, 1)
        dec_out, _ = self.decoder(dec_in)
        return self.out_fc(dec_out)


def per_feature_errors(model, X, batch_size, device):
    n = len(X)
    n_features = X.shape[2]
    out = np.zeros((n, n_features), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(device)
            recon = model(xb)
            err = torch.mean((recon - xb) ** 2, dim=1)
            out[i:i + batch_size] = err.cpu().numpy()
    return out


def wid_to_first_index(meta):
    wid_col = meta["window_id"].values
    mapping = {}
    for idx, wid in enumerate(wid_col):
        if wid not in mapping:
            mapping[int(wid)] = idx
    return mapping


def confidence_level(score):
    if score is None: return None
    if score > 1.5: return "High"
    if score > 0.5: return "Medium"
    return "Low"


def status_from(pred, gt):
    if gt is None: return None
    if pred == 1 and gt == 1: return "TP"
    if pred == 1 and gt == 0: return "FP"
    if pred == 0 and gt == 1: return "FN"
    return "TN"


def run_diagnosis(config_path: str) -> Path:
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    prefix = cfg.get("name", "").lower()
    work_dir = project_root / cfg.get("work_dir", f"out/{prefix}")
    
    split_dir = work_dir / "7_split" / prefix
    seq_dir = work_dir / "8_sequences" / prefix
    train_dir = work_dir / "9_train"
    out_dir = work_dir / "11_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[{prefix.upper()}] Running Diagnosis (Attribution)...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 64

    with open(train_dir / f"{prefix}_report.json", "r", encoding="utf-8") as f:
        report = json.load(f)
    with open(train_dir / f"{prefix}_threshold.json", "r", encoding="utf-8") as f:
        threshold = float(json.load(f)["value"])
    with open(split_dir / f"{prefix}_features.json", "r", encoding="utf-8") as f:
        features = json.load(f)

    n_features = len(features)
    
    errors = np.load(train_dir / f"{prefix}_test_errors.npy")
    preds = np.load(train_dir / f"{prefix}_test_preds.npy")
    X = np.load(seq_dir / f"{prefix}_seq_test.npy")
    
    gt_path = seq_dir / f"{prefix}_seq_test_gt.npy"
    gt_raw = np.load(gt_path) if gt_path.exists() else None
    wids = np.load(seq_dir / f"{prefix}_seq_test_wid.npy")
    
    meta = pd.read_csv(split_dir / f"{prefix}_meta_test.csv", usecols=["timestamp", "window_id", "segment"], parse_dates=["timestamp"])

    has_gt = gt_raw is not None and int(gt_raw.sum()) > 0
    n_seq = len(errors)
    seq_len = X.shape[1]
    n_anom = int(preds.sum())

    wid_to_idx = wid_to_first_index(meta)
    last_row = len(meta) - 1
    ts_start = np.empty(n_seq, dtype=object)
    ts_end = np.empty(n_seq, dtype=object)
    segments = np.empty(n_seq, dtype=object)

    for i in range(n_seq):
        start_idx = wid_to_idx.get(int(wids[i]))
        if start_idx is None:
            ts_start[i] = ts_end[i] = segments[i] = None
            continue
        end_idx = min(start_idx + seq_len - 1, last_row)
        ts_start[i] = meta.iloc[start_idx]["timestamp"]
        ts_end[i] = meta.iloc[end_idx]["timestamp"]
        segments[i] = meta.iloc[start_idx]["segment"]

    conf_score = (errors - threshold) / threshold
    conf_level = np.array([confidence_level(float(s)) if p == 1 else None for s, p in zip(conf_score, preds)], dtype=object)

    culprit_data = {}
    if n_anom > 0:
        model = LSTMAutoencoder(n_features=n_features, hidden_size=64, latent_dim=16, num_layers=1).to(device)
        model.load_state_dict(torch.load(train_dir / f"{prefix}_model.pt", map_location=device))
        
        anom_idx = np.where(preds == 1)[0]
        X_anom = X[anom_idx]
        pfe = per_feature_errors(model, X_anom, batch_size, device)

        for local_i, global_i in enumerate(anom_idx):
            feat_err = pfe[local_i]
            z = X[global_i]
            z_max = np.max(np.abs(z), axis=0)
            z_mean = np.mean(z, axis=0)
            top = np.argsort(feat_err)[-3:][::-1]
            culprit_data[int(global_i)] = [
                {
                    "sensor": features[fi] if fi < len(features) else f"f{fi}",
                    "error": float(feat_err[fi]),
                    "zscore_max": float(z_max[fi]),
                    "direction": "above" if z_mean[fi] >= 0 else "below",
                } for fi in top
            ]

    rows = []
    for i in range(n_seq):
        p = int(preds[i])
        g = int(gt_raw[i]) if has_gt else None
        row = {
            "seq_id": i,
            "window_id_start": int(wids[i]),
            "timestamp_start": ts_start[i],
            "timestamp_end": ts_end[i],
            "segment": segments[i],
            "reconstruction_error": round(float(errors[i]), 6),
            "threshold": round(threshold, 6),
            "confidence_score": round(float(conf_score[i]), 4),
            "confidence_level": conf_level[i],
            "prediction": p,
            "gt": g,
            "status": status_from(p, g),
        }
        culprits = culprit_data.get(i, [])
        for slot in range(3):
            key = f"culprit_{slot + 1}"
            if slot < len(culprits):
                c = culprits[slot]
                row[f"{key}_sensor"] = c["sensor"]
                row[f"{key}_error"] = round(c["error"], 6)
                row[f"{key}_zscore_max"] = round(c["zscore_max"], 4)
                row[f"{key}_direction"] = c["direction"]
            else:
                row[f"{key}_sensor"] = None
                row[f"{key}_error"] = None
                row[f"{key}_zscore_max"] = None
                row[f"{key}_direction"] = None
        rows.append(row)

    df = pd.DataFrame(rows)
    out_path = out_dir / f"{prefix}_diagnosis.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig", float_format="%.6f")

    logger.info(f"[{prefix.upper()}] Diagnosis completed. Saved to {out_path}")
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"
    for config_name in ["iot.json", "metro.json", "pump.json"]:
        try:
            run_diagnosis(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Diagnosis failed: {exc}")