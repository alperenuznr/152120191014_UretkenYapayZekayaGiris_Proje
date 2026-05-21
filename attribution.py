"""
attribution.py — Latent dimension attribution analysis.

For each latent dimension z_i, we sweep it from -2σ to +2σ while keeping
all other dimensions fixed, decode the result, and compute the Pearson
correlation between the z_i value and each input feature's decoded value.
The feature with the highest |r| is reported as the "controlling" feature.

Usage
-----
python attribution.py --model_path models/beta_vae_beta8.pt \\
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
import seaborn as sns
import torch
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.loader import UNSWDataLoader
from model.beta_vae import BetaVAE

torch.manual_seed(42)
np.random.seed(42)


def load_model(model_path: str, device):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}\nRun train.py first."
        )
    ckpt = torch.load(model_path, map_location=device)
    model = BetaVAE(
        input_dim=ckpt["input_dim"],
        latent_dim=ckpt["latent_dim"],
        beta=ckpt["beta"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, float(ckpt["beta"])


def compute_attributions(
    model: BetaVAE,
    data: np.ndarray,
    feature_names: np.ndarray,
    device,
    n_samples: int = 100,
    n_steps: int = 10,
):
    """
    Returns
    -------
    attribution_matrix : ndarray, shape (latent_dim, n_features)
        Absolute Pearson r for each (z_i, feature_j) pair.
    records : list[dict]
        Row per latent dimension with top/second feature and correlation.
    """
    model.eval()
    latent_dim = model.latent_dim
    n_features = len(feature_names)

    rng = np.random.default_rng(42)
    idx = rng.choice(len(data), min(n_samples, len(data)), replace=False)
    X_sample = torch.FloatTensor(data[idx]).to(device)

    with torch.no_grad():
        mu, _ = model.encode(X_sample)

    mu_np = mu.cpu().numpy()
    z_std = np.maximum(mu_np.std(axis=0), 0.01)   # avoid degenerate range

    attribution_matrix = np.zeros((latent_dim, n_features))
    records = []

    for i in range(latent_dim):
        z_range = np.linspace(-2.0 * z_std[i], 2.0 * z_std[i], n_steps)

        # Shape: (n_steps, n_features)
        trajectories = np.zeros((n_steps, n_features))

        with torch.no_grad():
            for step, z_val in enumerate(z_range):
                z_mod = mu.clone()
                z_mod[:, i] = float(z_val)
                decoded = model.decode(z_mod)           # (n_samples, n_features)
                trajectories[step] = decoded.mean(dim=0).cpu().numpy()

        # Pearson r between z_i sweep values and each feature's trajectory
        correlations = np.zeros(n_features)
        for j in range(n_features):
            col = trajectories[:, j]
            if col.std() > 1e-8:
                r, _ = pearsonr(z_range, col)
                correlations[j] = abs(r)

        attribution_matrix[i] = correlations

        sorted_idx = np.argsort(correlations)[::-1]
        top_feat = feature_names[sorted_idx[0]]
        top_r = correlations[sorted_idx[0]]
        sec_feat = feature_names[sorted_idx[1]] if n_features > 1 else "N/A"
        sec_r = correlations[sorted_idx[1]] if n_features > 1 else 0.0

        records.append(
            {
                "z_dimension": i,
                "top_feature": top_feat,
                "correlation_r": round(top_r, 4),
                "second_feature": sec_feat,
                "second_r": round(sec_r, 4),
            }
        )
        print(
            f"  z_{i:2d}  top={top_feat:<22s} r={top_r:.3f}  "
            f"second={sec_feat:<22s} r={sec_r:.3f}"
        )

    return attribution_matrix, records


def main():
    parser = argparse.ArgumentParser(description="Latent Dimension Attribution Analysis")
    parser.add_argument(
        "--model_path", type=str, default="models/beta_vae_beta8.pt",
        help="Path to a trained .pt checkpoint",
    )
    parser.add_argument(
        "--data_path", type=str, default="data/datasets/",
        help="Directory containing UNSW-NB15 CSV files",
    )
    parser.add_argument(
        "--n_samples", type=int, default=100,
        help="Number of normal samples used for the latent traversal",
    )
    parser.add_argument(
        "--n_steps", type=int, default=10,
        help="Number of interpolation steps per latent dimension",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_loader = UNSWDataLoader(data_path=args.data_path)
    _, _, _, data_info = data_loader.load()

    X_test = data_info["X_test"]
    y_test = data_info["y_test"]
    feature_names = np.array(data_info["feature_names"])

    X_normal = X_test[y_test == 0]
    if len(X_normal) == 0:
        raise ValueError("No normal samples found in test set.")

    model, beta = load_model(args.model_path, device)
    print(f"Model loaded: β={beta}, latent_dim={model.latent_dim}")
    print(f"Using {min(args.n_samples, len(X_normal))} normal samples for traversal\n")

    attr_matrix, records = compute_attributions(
        model, X_normal, feature_names, device,
        n_samples=args.n_samples, n_steps=args.n_steps,
    )

    # Save CSV
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv("results/attribution_table.csv", index=False)
    print(f"\nAttribution table saved → results/attribution_table.csv")

    # Rapordaki eşik: r > 0.7 → boyut atıf oranı
    meaningful = df[df["correlation_r"] > 0.7]
    pct = 100 * len(meaningful) / len(df)
    print(f"Boyut atıf oranı (r > 0.7): {len(meaningful)}/{len(df)} ({pct:.1f}%)")
    if len(meaningful):
        print(meaningful.to_string(index=False))

    # Attribution heatmap
    fig_w = max(14, len(feature_names) * 0.35)
    fig_h = max(5, model.latent_dim * 0.45)
    plt.figure(figsize=(fig_w, fig_h))
    ax = sns.heatmap(
        attr_matrix,
        xticklabels=feature_names,
        yticklabels=[f"z_{i}" for i in range(model.latent_dim)],
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        cbar_kws={"label": "|Pearson r|"},
    )
    plt.title(f"Latent Dimension Attribution Heatmap  (β={beta})", fontsize=13)
    plt.xlabel("Input Features", fontsize=10)
    plt.ylabel("Latent Dimensions", fontsize=10)
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig("results/attribution_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Attribution heatmap saved → results/attribution_heatmap.png")

    print("\nAttribution analysis complete.")


if __name__ == "__main__":
    main()
