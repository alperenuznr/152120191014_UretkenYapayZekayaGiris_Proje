"""
visualize.py — Summary visualisations across all three beta models.

Generates:
  1. results/tsne_comparison.png          — 3-panel t-SNE (β=1,4,8)
  2. results/beta_comparison_chart.png    — grouped bar chart of all metrics
  3. results/reconstruction_error_dist.png — error histogram for β=8

Usage
-----
python visualize.py --model_path models/ --data_path data/datasets/
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.loader import UNSWDataLoader
from model.beta_vae import BetaVAE

torch.manual_seed(42)
np.random.seed(42)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def try_load_model(path: str, device):
    """Return (model, beta) or None if file is missing."""
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location=device)
    m = BetaVAE(
        input_dim=ckpt["input_dim"],
        latent_dim=ckpt["latent_dim"],
        beta=ckpt["beta"],
    ).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m, float(ckpt["beta"])


@torch.no_grad()
def encode_subset(model: BetaVAE, data: np.ndarray, device, bs: int = 512):
    mus = []
    t = torch.FloatTensor(data)
    for i in range(0, len(t), bs):
        mu, _ = model.encode(t[i : i + bs].to(device))
        mus.append(mu.cpu().numpy())
    return np.concatenate(mus)


@torch.no_grad()
def compute_errors(model: BetaVAE, data: np.ndarray, device, bs: int = 512):
    errs = []
    t = torch.FloatTensor(data)
    for i in range(0, len(t), bs):
        x = t[i : i + bs].to(device)
        errs.append(model.reconstruction_error(x).cpu().numpy())
    return np.concatenate(errs)


# ---------------------------------------------------------------------------
# Plot 1 — t-SNE comparison
# ---------------------------------------------------------------------------

def plot_tsne_comparison(models_dict: dict, data_info: dict, device):
    X_test = data_info["X_test"]
    y_test = data_info["y_test"]

    # Subsample for speed
    cap = 3000
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_test), min(cap, len(X_test)), replace=False)
    X_sub = X_test[idx]
    y_sub = y_test[idx]

    valid_betas = [(b, m) for b, m in sorted(models_dict.items()) if m is not None]
    n = len(valid_betas)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (beta, model) in zip(axes, valid_betas):
        print(f"  t-SNE for β={beta} …")
        Z = encode_subset(model, X_sub, device)
        Z_2d = TSNE(n_components=2, perplexity=30, random_state=42,
                    max_iter=1000).fit_transform(Z)

        nm = y_sub == 0
        at = y_sub == 1
        ax.scatter(Z_2d[nm, 0], Z_2d[nm, 1],
                   c="steelblue", alpha=0.35, s=6, label="Normal")
        ax.scatter(Z_2d[at, 0],  Z_2d[at, 1],
                   c="crimson",  alpha=0.50, s=6, label="Attack")
        ax.set_title(f"β={beta}", fontsize=13)
        ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        ax.legend(fontsize=8, markerscale=2)
        ax.grid(True, alpha=0.2)

    plt.suptitle("Latent Space t-SNE  (Normal vs Attack)", fontsize=14, y=1.01)
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/tsne_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("t-SNE comparison → results/tsne_comparison.png")


# ---------------------------------------------------------------------------
# Plot 2 — Beta comparison bar chart
# ---------------------------------------------------------------------------

def plot_beta_comparison(csv_path: str = "results/evaluation_results.csv"):
    if not os.path.exists(csv_path):
        print(f"[visualize] Evaluation results not found ({csv_path}). "
              "Run evaluate.py first.")
        return

    df = pd.read_csv(csv_path).sort_values("beta")

    metrics = ["precision", "recall", "f1_score", "auc_roc", "mig_score"]
    labels  = ["Precision", "Recall", "F1-Score", "AUC-ROC", "MIG Score"]
    avail   = [(m, l) for m, l in zip(metrics, labels) if m in df.columns]

    x      = np.arange(len(df))
    width  = 0.15
    colors = plt.cm.Set2(np.linspace(0, 1, len(avail)))

    fig, ax = plt.subplots(figsize=(11, 6))
    for offset, ((metric, label), color) in enumerate(zip(avail, colors)):
        bars = ax.bar(x + offset * width, df[metric], width,
                      label=label, color=color, alpha=0.85, edgecolor="white")
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x + width * (len(avail) - 1) / 2)
    ax.set_xticklabels([f"β={int(b)}" for b in df["beta"]], fontsize=12)
    ax.set_xlabel("Beta Value", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Beta-VAE Performance Comparison", fontsize=14)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25, axis="y")
    plt.tight_layout()
    plt.savefig("results/beta_comparison_chart.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Beta comparison chart → results/beta_comparison_chart.png")


# ---------------------------------------------------------------------------
# Plot 3 — Reconstruction error distribution (β=8)
# ---------------------------------------------------------------------------

def plot_error_distribution(model: BetaVAE, data_info: dict, device, beta: float):
    train_normal = data_info["train_normal"]
    X_test       = data_info["X_test"]
    y_test       = data_info["y_test"]

    print("  Computing reconstruction errors …")
    tr_errs = compute_errors(model, train_normal, device)
    threshold = float(np.percentile(tr_errs, 95))

    nm_errs = compute_errors(model, X_test[y_test == 0], device)
    at_errs = compute_errors(model, X_test[y_test == 1], device)

    # Cap x-axis at 99th percentile of attacks for readability
    x_max = float(np.percentile(at_errs, 99))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(nm_errs, bins=80, alpha=0.60, color="steelblue",
            label="Normal Traffic", density=True, range=(0, x_max))
    ax.hist(at_errs, bins=80, alpha=0.60, color="crimson",
            label="Attack Traffic", density=True, range=(0, x_max))
    ax.axvline(threshold, color="black", linestyle="--", linewidth=2,
               label=f"Threshold (95th pct) = {threshold:.4f}")
    ax.set_xlabel("Reconstruction Error (MSE)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(f"Reconstruction Error Distribution  (β={beta})", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/reconstruction_error_dist.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Reconstruction error distribution → results/reconstruction_error_dist.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Summary visualisations for Beta-VAE IDS")
    parser.add_argument("--model_path", type=str, default="models/",
                        help="Directory containing .pt model files")
    parser.add_argument("--data_path",  type=str, default="data/datasets/")
    parser.add_argument("--betas", type=int, nargs="+", default=[1, 4, 8],
                        help="Beta values to include in the t-SNE comparison")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    loader = UNSWDataLoader(data_path=args.data_path)
    _, _, _, data_info = loader.load()

    # Load all requested models
    models_dict = {}
    for b in args.betas:
        path   = os.path.join(args.model_path, f"beta_vae_beta{b}.pt")
        result = try_load_model(path, device)
        if result is None:
            print(f"[visualize] Warning: model for β={b} not found at {path}")
            models_dict[b] = None
        else:
            models_dict[b], _ = result

    if all(m is None for m in models_dict.values()):
        raise FileNotFoundError(
            "No model files found. Run train.py first."
        )

    os.makedirs("results", exist_ok=True)

    # 1 — t-SNE comparison
    print("\n[1] t-SNE comparison …")
    plot_tsne_comparison(models_dict, data_info, device)

    # 2 — Beta comparison bar chart
    print("\n[2] Beta comparison chart …")
    plot_beta_comparison()

    # 3 — Reconstruction error distribution (β=8 preferred, else largest available)
    beta8 = models_dict.get(8)
    if beta8 is None:
        # Fall back to largest available beta
        available = [(b, m) for b, m in models_dict.items() if m is not None]
        if available:
            best_b, beta8 = max(available, key=lambda t: t[0])
            print(f"\n[3] β=8 not found; using β={best_b} for error distribution …")
        else:
            beta8 = None
    else:
        best_b = 8

    if beta8 is not None:
        print(f"\n[3] Reconstruction error distribution (β={best_b}) …")
        plot_error_distribution(beta8, data_info, device, beta=best_b)
    else:
        print("[3] Skipped — no model available.")

    print("\nAll visualisations complete.")


if __name__ == "__main__":
    main()
