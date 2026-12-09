import json
import logging
import random
import time
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_sequences(data_dir, prefix, split):
    x_path = data_dir / f"{prefix}_seq_{split}.npy"
    gt_path = data_dir / f"{prefix}_seq_{split}_gt.npy"
    if not x_path.exists():
        raise FileNotFoundError(f"missing {x_path}")
    X = np.load(x_path).astype(np.float32)
    gt = np.load(gt_path).astype(np.int32) if gt_path.exists() else None
    return X, gt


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


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total, count = 0.0, 0
    for xb, _ in loader:
        xb = xb.to(device)
        optimizer.zero_grad()
        recon = model(xb)
        loss = criterion(recon, xb)
        loss.backward()
        optimizer.step()
        total += loss.item()
        count += 1
    return total / max(count, 1)


def eval_loss(model, loader, criterion, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            recon = model(xb)
            total += criterion(recon, xb).item()
            count += 1
    return total / max(count, 1)


def compute_errors(model, X, batch_size, device):
    model.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(device)
            recon = model(xb)
            per_seq = torch.mean((recon - xb) ** 2, dim=(1, 2))
            chunks.append(per_seq.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def compute_metrics(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def run_training(config_path: str) -> Path:
    """
    Trains the LSTM Autoencoder for the given dataset.
    Reads from 8_sequences, writes to 9_train.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    dataset_name = cfg.get("name", "").lower()
    work_dir = project_root / cfg.get("work_dir", f"out/{dataset_name}")
    
    data_dir = work_dir / "8_sequences" / dataset_name
    out_dir = work_dir / "9_train"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    logger.info(f"[{dataset_name.upper()}] Starting LSTM Training on {device}")

    X_train, _ = load_sequences(data_dir, dataset_name, "train")
    X_val, _ = load_sequences(data_dir, dataset_name, "val")
    X_test, gt_test = load_sequences(data_dir, dataset_name, "test")
    n_features = X_train.shape[2]
    
    logger.info(f"[{dataset_name.upper()}] shapes: train={X_train.shape} val={X_val.shape} test={X_test.shape}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(X_train)),
        batch_size=batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(X_val)),
        batch_size=batch_size, shuffle=False,
    )

    model = LSTMAutoencoder(n_features, hidden_size, latent_dim, num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_epoch = -1
    best_state = None
    no_improve = 0

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = eval_loss(model, val_loader, criterion, device)
        
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            logger.info(f"[{dataset_name.upper()}] Epoch {epoch:3d}/{epochs} | train={train_loss:.6f} | val={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"[{dataset_name.upper()}] Early stopping at epoch {epoch}. Best epoch: {best_epoch}")
                break

    model.load_state_dict(best_state)

    val_errors = compute_errors(model, X_val, batch_size, device)
    test_errors = compute_errors(model, X_test, batch_size, device)

    top_k = cfg.get("top_k_alerts")
    if top_k is not None and int(top_k) > 0:
        k = int(top_k)
        sorted_errors = np.sort(test_errors)[::-1]
        threshold = float(sorted_errors[k]) if k < len(sorted_errors) else float(np.percentile(val_errors, pct))
        threshold_mode = "top_k"
        logger.info(f"[{dataset_name.upper()}] Using Top-K threshold (k={k})")
    else:
        threshold = float(np.percentile(val_errors, pct))
        threshold_mode = "percentile"

    test_preds = (test_errors > threshold).astype(int)

    report = {
        "prefix": dataset_name,
        "training": {"best_epoch": int(best_epoch), "best_val_loss": float(best_val)},
        "threshold": {"value": threshold, "percentile": pct, "mode": threshold_mode},
    }

    if gt_test is not None and gt_test.sum() > 0:
        metrics = compute_metrics(gt_test, test_preds)
        report["metrics"] = metrics
        logger.info(f"[{dataset_name.upper()}] Test Metrics -> F1={metrics['f1']}, Precision={metrics['precision']}, Recall={metrics['recall']}")

    # Save artifacts
    torch.save(model.state_dict(), out_dir / f"{dataset_name}_model.pt")
    
    with open(out_dir / f"{dataset_name}_threshold.json", "w", encoding="utf-8") as f:
        json.dump(report["threshold"], f, indent=2)
    

    np.save(out_dir / f"{dataset_name}_val_errors.npy", val_errors)
    np.save(out_dir / f"{dataset_name}_test_errors.npy", test_errors)
    np.save(out_dir / f"{dataset_name}_test_preds.npy", test_preds)
    with open(out_dir / f"{dataset_name}_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if "metrics" in report:
        metrics_df = pd.DataFrame([report["metrics"]])
        metrics_df.to_csv(out_dir / f"{dataset_name}_metrics.csv", index=False)    

    logger.info(f"[{dataset_name.upper()}] Training completed. Models saved to {out_dir}")
    return out_dir
# ==========================================
# TEST BLOCK
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s"
    )

    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    for config_name in ["iot.json","metro.json", "pump.json"]:
        try:
            run_training(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] Training failed: {exc}")