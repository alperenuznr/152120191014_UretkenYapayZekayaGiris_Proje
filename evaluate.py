"""
evaluate.py — Evaluate trained Beta-VAE models for anomaly detection.

Usage
-----
python evaluate.py --model_path models/ --data_path data/datasets/
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.loader import UNSWDataLoader
from model.beta_vae import BetaVAE

torch.manual_seed(42)
np.random.seed(42)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def load_model(model_path: str, device):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}\n"
            "Run train.py first to generate model files."
        )
    ckpt = torch.load(model_path, map_location=device)
    model = BetaVAE(
        input_dim=ckpt["input_dim"],
        latent_dim=ckpt["latent_dim"],
        beta=ckpt["beta"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["beta"]


def compute_errors(model: BetaVAE, data: np.ndarray, device, batch_size: int = 512):
    """Return per-sample MSE reconstruction errors (numpy array)."""
    model.eval()
    errors = []
    tensor = torch.FloatTensor(data)
    with torch.no_grad():
        for i in range(0, len(tensor), batch_size):
            x = tensor[i : i + batch_size].to(device)
            errors.append(model.reconstruction_error(x).cpu().numpy())
    return np.concatenate(errors)


def encode_data(model: BetaVAE, data: np.ndarray, device, batch_size: int = 512):
    """Return mu vectors for all samples."""
    model.eval()
    mus = []
    tensor = torch.FloatTensor(data)
    with torch.no_grad():
        for i in range(0, len(tensor), batch_size):
            x = tensor[i : i + batch_size].to(device)
            mu, _ = model.encode(x)
            mus.append(mu.cpu().numpy())
    return np.concatenate(mus)


# ---------------------------------------------------------------------------
# Optimal threshold via validation set
# ---------------------------------------------------------------------------

def find_optimal_threshold(model: BetaVAE, X_val: np.ndarray, y_val: np.ndarray, device):
    """
    Grid-search over candidate thresholds on the validation set and return
    the one that maximises F1-score, along with the best validation F1.
    """
    val_errors = compute_errors(model, X_val, device)

    # 500 evenly spaced quantile points as candidates
    candidates = np.unique(
        np.percentile(val_errors, np.linspace(0.5, 99.5, 500))
    )

    best_f1, best_t = 0.0, float(candidates[0])
    for t in candidates:
        pred = (val_errors > t).astype(int)
        f = f1_score(y_val, pred, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, float(t)

    return best_t, best_f1


# ---------------------------------------------------------------------------
# Mutual Information Gap (MIG)
# ---------------------------------------------------------------------------

def compute_mig(model: BetaVAE, data: np.ndarray, device, n_samples: int = 2000):
    """
    MIG score: mean over latent dims of (top MI - second top MI) / normaliser.

    Higher score → more disentangled latent space.
    Returns scalar in approximately [0, 1].
    """
    rng = np.random.default_rng(42)
    idx = rng.choice(len(data), min(n_samples, len(data)), replace=False)
    X_sub = data[idx]
    Z = encode_data(model, X_sub, device)   # (n_samples, latent_dim)

    latent_dim, n_feats = Z.shape[1], X_sub.shape[1]
    mi_matrix = np.zeros((latent_dim, n_feats))

    for i in range(latent_dim):
        z_col = Z[:, i].reshape(-1, 1)
        for j in range(n_feats):
            try:
                mi_matrix[i, j] = mutual_info_regression(
                    z_col, X_sub[:, j], random_state=42
                )[0]
            except Exception:
                mi_matrix[i, j] = 0.0

    # Normalise each column (per feature) so values sum to 1
    col_sums = mi_matrix.sum(axis=0, keepdims=True) + 1e-10
    mi_norm = mi_matrix / col_sums

    mig_per_dim = []
    for i in range(latent_dim):
        row = np.sort(mi_norm[i])[::-1]
        gap = row[0] - row[1] if len(row) >= 2 else row[0]
        mig_per_dim.append(gap)

    return float(np.mean(mig_per_dim)), mi_matrix


# ---------------------------------------------------------------------------
# Single-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model: BetaVAE, beta: float, data_info: dict, device):
    train_normal = data_info["train_normal"]
    X_val  = data_info["X_val"]
    y_val  = data_info["y_val"]
    X_test = data_info["X_test"]
    y_test = data_info["y_test"]
    feature_names = data_info["feature_names"]

    # Threshold: optimal F1 on validation set (rapordaki yöntem)
    train_errors = compute_errors(model, train_normal, device)
    print(f"  Searching optimal threshold on validation set …")
    threshold, val_f1 = find_optimal_threshold(model, X_val, y_val, device)
    print(f"  Optimal threshold = {threshold:.6f}  (val F1 = {val_f1:.4f})")

    # Reconstruction errors for test set
    test_errors = compute_errors(model, X_test, device)
    y_pred = (test_errors > threshold).astype(int)

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_test, test_errors)
    except ValueError:
        auc = float("nan")

    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'─'*62}")
    print(f"  β={beta}  |  threshold = {threshold:.6f}")
    print(f"{'─'*62}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  AUC-ROC   : {auc:.4f}")
    print("\n  Confusion Matrix:")
    print(cm)
    print(f"\n{classification_report(y_test, y_pred, target_names=['Normal','Attack'], zero_division=0)}")

    # Confusion matrix plot
    os.makedirs("results", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Normal", "Attack"], yticklabels=["Normal", "Attack"],
    )
    ax.set_title(f"Confusion Matrix  (β={beta})")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(f"results/confusion_matrix_beta{int(beta)}.png", dpi=150, bbox_inches="tight")
    plt.close()

    # MIG score
    print(f"  Computing MIG score …")
    mig_score, mi_matrix = compute_mig(model, X_test, device)
    print(f"  MIG Score : {mig_score:.4f}")

    # Attribution rate (r > 0.7) — rapordaki "boyut atıf oranı" metriği
    attr_csv = "results/attribution_table.csv"
    if os.path.exists(attr_csv):
        attr_df = pd.read_csv(attr_csv)
        attr_rate = round(100 * (attr_df["correlation_r"] > 0.7).mean(), 1)
    else:
        attr_rate = float("nan")
    print(f"  Attribution Rate (r>0.7): {attr_rate}%")

    return {
        "beta": beta,
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc_roc": auc,
        "mig_score": mig_score,
        "attribution_rate_pct": attr_rate,
        "train_errors": train_errors,
        "test_errors": test_errors,
        "y_pred": y_pred,
        "y_test": y_test,
        "mi_matrix": mi_matrix,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate Beta-VAE anomaly detectors")
    parser.add_argument(
        "--model_path", type=str, default="models/",
        help="Directory with .pt files, or path to a single .pt file",
    )
    parser.add_argument(
        "--data_path", type=str, default="data/datasets/",
        help="Directory containing UNSW-NB15 CSV files",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    loader = UNSWDataLoader(data_path=args.data_path, batch_size=args.batch_size)
    _, _, _, data_info = loader.load()

    # Collect model files
    if os.path.isdir(args.model_path):
        model_files = sorted(
            os.path.join(args.model_path, f)
            for f in os.listdir(args.model_path)
            if f.endswith(".pt") and "beta_vae_beta" in f
        )
    else:
        model_files = [args.model_path]

    if not model_files:
        raise FileNotFoundError(
            f"No model files found in '{args.model_path}'. Run train.py first."
        )

    all_results = []
    for mf in model_files:
        model, beta = load_model(mf, device)
        result = evaluate_model(model, beta, data_info, device)
        all_results.append(result)

    # Summary table
    print(f"\n{'='*62}")
    print("  SUMMARY")
    print(f"{'='*62}")
    header = f"{'Beta':>6}  {'Threshold':>12}  {'Precision':>10}  {'Recall':>8}  {'F1':>7}  {'AUC-ROC':>8}  {'MIG':>7}"
    print(header)
    print("─" * len(header))

    rows = []
    for r in all_results:
        print(
            f"{r['beta']:>6.0f}  {r['threshold']:>12.6f}  "
            f"{r['precision']:>10.4f}  {r['recall']:>8.4f}  "
            f"{r['f1']:>7.4f}  {r['auc_roc']:>8.4f}  {r['mig_score']:>7.4f}"
        )
        rows.append(
            {
                "beta": r["beta"],
                "threshold": round(r["threshold"], 6),
                "precision": round(r["precision"], 4),
                "recall": round(r["recall"], 4),
                "f1_score": round(r["f1"], 4),
                "auc_roc": round(r["auc_roc"], 4),
                "mig_score": round(r["mig_score"], 4),
                "attribution_rate_pct": r["attribution_rate_pct"],
            }
        )

    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows)
    out = "results/evaluation_results.csv"
    df.to_csv(out, index=False)
    print(f"\nResults saved → {out}")


if __name__ == "__main__":
    main()
