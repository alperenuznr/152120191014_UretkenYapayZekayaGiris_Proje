"""
counterfactual.py — Counterfactual path analysis.

Selects the 5 "most normal" test samples, then linearly interpolates each
sample's latent vector toward the nearest attack-cluster centre (K-Means,
k=9) and records how the anomaly score and feature values change step by step.

Usage
-----
python counterfactual.py --model_path models/beta_vae_beta8.pt \\
                         --data_path data/datasets/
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
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.loader import UNSWDataLoader
from model.beta_vae import BetaVAE

torch.manual_seed(42)
np.random.seed(42)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_model(path: str, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}\nRun train.py first.")
    ckpt = torch.load(path, map_location=device)
    model = BetaVAE(
        input_dim=ckpt["input_dim"],
        latent_dim=ckpt["latent_dim"],
        beta=ckpt["beta"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, float(ckpt["beta"])


@torch.no_grad()
def encode_batch(model: BetaVAE, data: np.ndarray, device, bs: int = 512):
    mus = []
    t = torch.FloatTensor(data)
    for i in range(0, len(t), bs):
        mu, _ = model.encode(t[i : i + bs].to(device))
        mus.append(mu.cpu().numpy())
    return np.concatenate(mus)


@torch.no_grad()
def decode_vectors(model: BetaVAE, z: np.ndarray, device, bs: int = 512):
    out = []
    t = torch.FloatTensor(z)
    for i in range(0, len(t), bs):
        out.append(model.decode(t[i : i + bs].to(device)).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def reconstruction_error_single(model: BetaVAE, x_np: np.ndarray, device) -> float:
    """MSE reconstruction error for a single sample (1-D numpy array)."""
    x = torch.FloatTensor(x_np).unsqueeze(0).to(device)
    return model.reconstruction_error(x).item()


@torch.no_grad()
def batch_errors(model: BetaVAE, data: np.ndarray, device, bs: int = 512):
    errs = []
    t = torch.FloatTensor(data)
    for i in range(0, len(t), bs):
        errs.append(model.reconstruction_error(t[i : i + bs].to(device)).cpu().numpy())
    return np.concatenate(errs)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Counterfactual Path Analysis")
    parser.add_argument("--model_path", type=str, default="models/beta_vae_beta8.pt")
    parser.add_argument("--data_path",  type=str, default="data/datasets/")
    parser.add_argument("--n_examples", type=int, default=5,
                        help="Number of 'most-normal' samples to analyse")
    parser.add_argument("--n_clusters", type=int, default=9,
                        help="K for K-Means on attack latent vectors")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_loader = UNSWDataLoader(data_path=args.data_path)
    _, _, _, data_info = data_loader.load()

    X_test        = data_info["X_test"]
    y_test        = data_info["y_test"]
    feature_names = np.array(data_info["feature_names"])
    train_normal  = data_info["train_normal"]

    model, beta = load_model(args.model_path, device)
    print(f"Model: β={beta},  latent_dim={model.latent_dim}")

    # ── Anomaly threshold ────────────────────────────────────────────────
    tr_errors  = batch_errors(model, train_normal, device)
    threshold  = float(np.percentile(tr_errors, 95))
    print(f"Threshold (95th pct on training normals): {threshold:.6f}")

    # ── Select samples ───────────────────────────────────────────────────
    X_normal = X_test[y_test == 0]
    X_attack = X_test[y_test == 1]

    if len(X_normal) == 0:
        raise ValueError("No normal samples in test set.")
    if len(X_attack) == 0:
        raise ValueError("No attack samples in test set.")

    norm_errors    = batch_errors(model, X_normal, device)
    top_normal_idx = np.argsort(norm_errors)[: args.n_examples]
    selected       = X_normal[top_normal_idx]
    print(f"\nSelected {len(selected)} most-normal examples "
          f"(errors: {norm_errors[top_normal_idx].round(6)})")

    # ── Encode normals & attacks ─────────────────────────────────────────
    z_normals = encode_batch(model, selected, device)
    z_attacks = encode_batch(model, X_attack, device)

    k = min(args.n_clusters, len(X_attack))
    print(f"\nK-Means on {len(z_attacks):,} attack latent vectors  (k={k}) …")
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(z_attacks)
    centers = km.cluster_centers_          # (k, latent_dim)

    # ── Counterfactual paths ─────────────────────────────────────────────
    alphas   = np.linspace(0.0, 1.0, 11)  # 0.0, 0.1, …, 1.0
    all_rows = []
    score_curves = []                      # (n_examples, n_alphas) for plot

    for ex_id, (z_n, x_orig) in enumerate(zip(z_normals, selected)):
        dists    = np.linalg.norm(centers - z_n, axis=1)
        near_idx = int(np.argmin(dists))
        z_tgt    = centers[near_idx]
        print(f"\n  Example {ex_id}: nearest attack cluster = {near_idx}  "
              f"dist={dists[near_idx]:.4f}")

        scores = []
        for alpha in alphas:
            z_interp  = ((1.0 - alpha) * z_n + alpha * z_tgt).reshape(1, -1)
            x_decoded = decode_vectors(model, z_interp, device)[0]   # [0,1] space

            # Anomaly score = reconstruction error of the decoded point
            anom = reconstruction_error_single(model, x_decoded, device)
            scores.append(anom)

            # Feature-level deltas (in normalised space)
            for j, fname in enumerate(feature_names):
                all_rows.append(
                    {
                        "example_id":     ex_id,
                        "alpha":          round(float(alpha), 2),
                        "feature_name":   fname,
                        "original_value": round(float(x_orig[j]),    6),
                        "current_value":  round(float(x_decoded[j]), 6),
                        "delta":          round(float(x_decoded[j] - x_orig[j]), 6),
                        "anomaly_score":  round(float(anom), 6),
                    }
                )

        score_curves.append(scores)
        print(f"    anomaly score  α=0 → {scores[0]:.6f}   α=1 → {scores[-1]:.6f}")

    # ── Save CSV ─────────────────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(all_rows).to_csv("results/counterfactual_paths.csv", index=False)
    print("\nCounterfactual paths CSV → results/counterfactual_paths.csv")

    # ── Visualisation ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    colors  = plt.cm.tab10(np.linspace(0, 1, args.n_examples))

    for ex_id, (scores, c) in enumerate(zip(score_curves, colors)):
        ax.plot(alphas, scores, "o-", linewidth=2, color=c,
                label=f"Example {ex_id}  (init err={scores[0]:.4f})")

    ax.axhline(y=threshold, color="crimson", linestyle="--", linewidth=2,
               label=f"Threshold = {threshold:.4f}")
    ax.set_xlabel("α  (0 = normal,  1 = attack centre)", fontsize=12)
    ax.set_ylabel("Reconstruction Error (anomaly score)", fontsize=12)
    ax.set_title(f"Counterfactual Paths: Normal → Attack  (β={beta})", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/counterfactual_path_viz.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Counterfactual path visualisation → results/counterfactual_path_viz.png")

    print("\nCounterfactual analysis complete.")


if __name__ == "__main__":
    main()
