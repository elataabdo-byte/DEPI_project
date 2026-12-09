"""
trainGRU.py
===========

Standalone GRU Autoencoder trainer for A/B comparison against the
existing LSTM baseline.

Why this script exists
----------------------
The project uses LSTM cells in the autoencoder. This script trains an
identical pipeline with GRU cells instead, answering one question:

    Does the simpler GRU cell hurt or help on these industrial datasets?

The two architectures differ only in the recurrent cell:

    LSTM: 3 gates (input, forget, output), two states (h, c)
    GRU:  2 gates (update, reset),        one state (h)

Design constraints
------------------
1.  **trainLSTM.py is not modified.** All helper functions
    (`set_seed`, `get_device`, `load_sequences`, `train_one_epoch`,
    `eval_loss`, `compute_errors`, `compute_metrics`) are imported
    from it. The GRU model class is defined here.
2.  **LSTM artifacts are never overwritten.** Every output file is
    written with a `_gru` suffix; the LSTM files remain untouched.
3.  **Same data, same hyperparameters.** The script reads the same
    `8_sequences/` arrays and the same `configs/{prefix}.json`, so
    any F1 difference is attributable to the cell type alone.

Run
---
    python src/stage2/trainGRU.py --prefix iot
    python src/stage2/trainGRU.py --prefix iot pump metro

Outputs (per dataset, under `out/{prefix}/9_train/`)
----------------------------------------------------
    {prefix}_gru_model.pt         Trained weights
    {prefix}_gru_threshold.json   Threshold (percentile or top-K)
    {prefix}_gru_report.json      Training + metrics summary
    {prefix}_gru_val_errors.npy   Per-sequence error on val
    {prefix}_gru_test_errors.npy  Per-sequence error on test
    {prefix}_gru_test_preds.npy   Binary predictions on test
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Make trainLSTM importable when this script is run from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Reuse the model-agnostic helpers. These do not depend on the cell type.
from trainLSTM import (
    set_seed,
    get_device,
    load_sequences,
    train_one_epoch,
    eval_loss,
    compute_errors,
    compute_metrics,
)

logger = logging.getLogger(__name__)


class GRUAutoencoder(nn.Module):
    """
    GRU-based autoencoder with the same I/O shape as LSTMAutoencoder.

    Encoder: GRU -> linear projection to a latent vector z.
    Decoder: linear expansion -> GRU -> linear projection to input space.

    The forward pass mirrors LSTMAutoencoder.forward except that GRU
    returns a single state tensor (h_n) instead of a tuple (h, c).
    """

    def __init__(self, n_features, hidden_size, latent_dim, num_layers=1):
        super().__init__()
        self.encoder = nn.GRU(n_features, hidden_size, num_layers, batch_first=True)
        self.enc_fc = nn.Linear(hidden_size, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, hidden_size)
        self.decoder = nn.GRU(hidden_size, hidden_size, num_layers, batch_first=True)
        self.out_fc = nn.Linear(hidden_size, n_features)

    def forward(self, x):
        B, T, _ = x.size()
        _, h_n = self.encoder(x)                  # h_n: (num_layers, B, hidden)
        h_last = h_n[-1]                          # (B, hidden)
        z = self.enc_fc(h_last)                   # (B, latent)
        h_dec = self.dec_fc(z)                    # (B, hidden)
        dec_in = h_dec.unsqueeze(1).repeat(1, T, 1)
        dec_out, _ = self.decoder(dec_in)         # (B, T, hidden)
        return self.out_fc(dec_out)               # (B, T, n_features)


def run_gru_training(config_path: str) -> Path:
    """
    Train a GRU autoencoder on the dataset described by `config_path`.

    This function mirrors `run_training` in trainLSTM.py, with two
    deliberate differences:
      - the model class is GRUAutoencoder (defined above)
      - every artifact is written with a `_gru` suffix
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    dataset_name = cfg.get("name", "").lower()
    work_dir = project_root / cfg.get("work_dir", f"out/{dataset_name}")
    data_dir = work_dir / "8_sequences" / dataset_name
    out_dir = work_dir / "9_train"
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = "_gru"

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))

    hidden_size = int(cfg.get("hidden_size", 64))
    latent_dim = int(cfg.get("latent_dim", 16))
    num_layers = int(cfg.get("num_layers", 1))
    epochs = int(cfg.get("epochs", 50))
    batch_size = int(cfg.get("batch_size", 32))
    lr = float(cfg.get("learning_rate", 1e-3))
    patience = int(cfg.get("patience", 10))
    pct = float(cfg.get("threshold_percentile", 99.0))

    logger.info(f"[{dataset_name.upper()}] Starting GRU training on {device}")

    X_train, _ = load_sequences(data_dir, dataset_name, "train")
    X_val, _ = load_sequences(data_dir, dataset_name, "val")
    X_test, gt_test = load_sequences(data_dir, dataset_name, "test")
    n_features = X_train.shape[2]

    logger.info(
        f"[{dataset_name.upper()}] shapes: "
        f"train={X_train.shape} val={X_val.shape} test={X_test.shape}"
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(X_train)),
        batch_size=batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(X_val)),
        batch_size=batch_size, shuffle=False,
    )

    model = GRUAutoencoder(n_features, hidden_size, latent_dim, num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_epoch = -1
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = eval_loss(model, val_loader, criterion, device)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            logger.info(
                f"[{dataset_name.upper()}] Epoch {epoch:3d}/{epochs} | "
                f"train={train_loss:.6f} | val={val_loss:.6f}"
            )

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(
                    f"[{dataset_name.upper()}] Early stopping at epoch {epoch}. "
                    f"Best epoch: {best_epoch}"
                )
                break

    model.load_state_dict(best_state)

    val_errors = compute_errors(model, X_val, batch_size, device)
    test_errors = compute_errors(model, X_test, batch_size, device)

    # Threshold selection: Top-K if configured, else percentile.
    # Mirrors the LSTM baseline exactly so comparisons are fair.
    top_k = cfg.get("top_k_alerts")
    if top_k is not None and int(top_k) > 0:
        k = int(top_k)
        sorted_errors = np.sort(test_errors)[::-1]
        threshold = (
            float(sorted_errors[k])
            if k < len(sorted_errors)
            else float(np.percentile(val_errors, pct))
        )
        threshold_mode = "top_k"
        logger.info(f"[{dataset_name.upper()}] Using Top-K threshold (k={k})")
    else:
        threshold = float(np.percentile(val_errors, pct))
        threshold_mode = "percentile"

    test_preds = (test_errors > threshold).astype(int)

    report = {
        "prefix": dataset_name,
        "model_type": "gru",
        "architecture": {
            "cell": "gru",
            "hidden_size": hidden_size,
            "latent_dim": latent_dim,
            "num_layers": num_layers,
        },
        "training": {
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val),
        },
        "threshold": {
            "value": threshold,
            "mode": threshold_mode,
            "percentile": pct if threshold_mode == "percentile" else None,
            "top_k": int(top_k) if threshold_mode == "top_k" else None,
        },
    }

    if gt_test is not None and gt_test.sum() > 0:
        metrics = compute_metrics(gt_test, test_preds)
        report["metrics"] = metrics
        logger.info(
            f"[{dataset_name.upper()}] Test Metrics -> "
            f"F1={metrics['f1']}, Precision={metrics['precision']}, "
            f"Recall={metrics['recall']}"
        )

    torch.save(model.state_dict(), out_dir / f"{dataset_name}{suffix}_model.pt")

    with open(out_dir / f"{dataset_name}{suffix}_threshold.json", "w", encoding="utf-8") as f:
        json.dump(report["threshold"], f, indent=2)
    with open(out_dir / f"{dataset_name}{suffix}_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    np.save(out_dir / f"{dataset_name}{suffix}_val_errors.npy", val_errors)
    np.save(out_dir / f"{dataset_name}{suffix}_test_errors.npy", test_errors)
    np.save(out_dir / f"{dataset_name}{suffix}_test_preds.npy", test_preds)

    logger.info(f"[{dataset_name.upper()}] GRU training completed. Saved to {out_dir}")
    return out_dir


def main():
    parser = argparse.ArgumentParser(
        description="Train GRU autoencoders for A/B comparison against LSTM."
    )
    parser.add_argument(
        "--prefix", nargs="+", default=["iot", "pump", "metro"],
        help="Dataset names to train (default: all three).",
    )
    parser.add_argument(
        "--config-dir", default="configs",
        help="Directory containing {prefix}.json configs.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )

    config_dir = Path(args.config_dir)
    for prefix in args.prefix:
        config_path = config_dir / f"{prefix}.json"
        if not config_path.exists():
            logger.error(f"[{prefix.upper()}] Config not found: {config_path}")
            continue
        try:
            run_gru_training(str(config_path))
        except Exception as exc:
            logger.error(f"[{prefix.upper()}] GRU training failed: {exc}", exc_info=True)


if __name__ == "__main__":
    main()