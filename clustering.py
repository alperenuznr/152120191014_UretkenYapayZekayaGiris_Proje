"""
clustering.py — Unsupervised attack-type clustering in latent space.

Uses the frozen encoder of the β=8 model to embed the test set, then runs
K-Means (k=9) and evaluates with Cluster Purity, ARI, and NMI.  Three
t-SNE plots are saved.

Usage
-----
python clustering.py --model_path models/beta_vae_beta8.pt \\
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
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    confusion_matrix,
    normalized_mutual_info_score,
)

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
    # Freeze all parameters
    for p in model.parameters():
        p.requires_grad_(False)
    return model, float(ckpt["beta"])


@torch.no_grad()
def encode_all(model: BetaVAE, data: np.ndarray, device, bs: int = 512):
    mus = []
    t = torch.FloatTensor(data)
    for i in range(0, len(t), bs):
        mu, _ = model.encode(t[i : i + bs].to(device))
        mus.append(mu.cpu().numpy())
    return np.concatenate(mus)


def cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of samples correctly assigned to their cluster's majority class."""
    cm = confusion_matrix(y_true, y_pred)
    return float(cm.max(axis=0).sum() / cm.sum())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Attack-Type Clustering in Latent Space")
    parser.add_argument("--model_path", type=str, default="models/beta_vae_beta8.pt")
    parser.add_argument("--data_path",  type=str, default="data/datasets/")
    parser.add_argument("--n_clusters", type=int, default=9)
    parser.add_argument("--tsne_perplexity", type=int, default=30)
    parser.add_argument("--tsne_max_samples", type=int, default=5000,
                        help="Cap t-SNE subset to this many samples for speed")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_loader = UNSWDataLoader(data_path=args.data_path)
    _, _, _, data_info = data_loader.load()

    X_test       = data_info["X_test"]
    y_test       = data_info["y_test"]
    attack_cats  = data_info["attack_cats_test"]

    # Normalise category strings
    cats = np.array(
        [str(c).strip() if str(c).strip() not in ("", "nan") else "Normal"
         for c in attack_cats]
    )
    cats[y_test == 0] = "Normal"

    print("\nTest-set composition:")
    unique_cats, counts = np.unique(cats, return_counts=True)
    for c, n in zip(unique_cats, counts):
        print(f"  {c:<25s}: {n:>6,}")

    model, beta = load_model(args.model_path, device)
    print(f"\nModel: β={beta},  latent_dim={model.latent_dim}")

    # ── Encode full test set ─────────────────────────────────────────────
    print("Encoding test set …")
    Z_all = encode_all(model, X_test, device)
    print(f"Latent matrix shape: {Z_all.shape}")

    # ── K-Means on attack samples only ───────────────────────────────────
    attack_mask = y_test == 1
    Z_atk = Z_all[attack_mask]
    cats_atk = cats[attack_mask]

    k = min(args.n_clusters, len(Z_atk))
    print(f"\nK-Means on {len(Z_atk):,} attack embeddings  (k={k}) …")
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = km.fit_predict(Z_atk)

    # Numeric true labels for sklearn metrics
    unique_atk_cats = np.unique(cats_atk)
    cat2idx = {c: i for i, c in enumerate(unique_atk_cats)}
    numeric_true = np.array([cat2idx[c] for c in cats_atk])

    purity = cluster_purity(numeric_true, cluster_labels)
    ari    = adjusted_rand_score(numeric_true, cluster_labels)
    nmi    = normalized_mutual_info_score(numeric_true, cluster_labels)

    print(f"\nClustering Metrics")
    print(f"  Cluster Purity : {purity:.4f}")
    print(f"  ARI            : {ari:.4f}")
    print(f"  NMI            : {nmi:.4f}")

    # ── Cluster → attack-type mapping ────────────────────────────────────
    print("\nCluster → Attack-Type Mapping:")
    mapping_rows = []
    for cl in range(k):
        mask = cluster_labels == cl
        if not mask.any():
            continue
        in_cluster = cats_atk[mask]
        vals, cnts = np.unique(in_cluster, return_counts=True)
        best = np.argmax(cnts)
        p_k = float(cnts[best]) / mask.sum()
        mapping_rows.append(
            {
                "cluster":          cl,
                "dominant_attack":  vals[best],
                "samples_in_cluster": int(mask.sum()),
                "purity":           round(p_k, 4),
            }
        )
        print(f"  Cluster {cl:2d}: {vals[best]:<22s}  n={mask.sum():>5,}  purity={p_k:.3f}")

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(mapping_rows).to_csv("results/cluster_mapping.csv", index=False)

    # ── t-SNE ─────────────────────────────────────────────────────────────
    cap = args.tsne_max_samples
    if len(Z_all) > cap:
        rng    = np.random.default_rng(42)
        sub    = rng.choice(len(Z_all), cap, replace=False)
    else:
        sub    = np.arange(len(Z_all))

    Z_sub    = Z_all[sub]
    y_sub    = y_test[sub]
    cats_sub = cats[sub]
    atk_sub  = y_sub == 1

    print(f"\nComputing t-SNE on {len(Z_sub):,} samples …")
    tsne  = TSNE(n_components=2, perplexity=args.tsne_perplexity,
                 random_state=42, max_iter=1000)
    Z_2d  = tsne.fit_transform(Z_sub)

    # Cluster predictions for the attack subset inside Z_sub
    Z_sub_atk = Z_sub[atk_sub]
    cl_sub     = km.predict(Z_sub_atk) if atk_sub.sum() > 0 else np.array([])

    # ── Plot 1: true binary labels ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(Z_2d[~atk_sub, 0], Z_2d[~atk_sub, 1],
               c="steelblue", alpha=0.35, s=6, label="Normal")
    ax.scatter(Z_2d[atk_sub,  0], Z_2d[atk_sub,  1],
               c="crimson",   alpha=0.50, s=6, label="Attack")
    ax.set_title(f"t-SNE — True Labels  (β={beta})", fontsize=13)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.legend(); ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig("results/clustering_tsne.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("t-SNE (true labels) → results/clustering_tsne.png")

    # ── Plot 2: coloured by attack category ───────────────────────────────
    uniq_plot  = np.unique(cats_sub)
    palette    = plt.cm.tab20(np.linspace(0, 1, len(uniq_plot)))
    fig, ax    = plt.subplots(figsize=(12, 9))
    for cat, col in zip(uniq_plot, palette):
        m = cats_sub == cat
        ax.scatter(Z_2d[m, 0], Z_2d[m, 1],
                   color=col, alpha=0.50, s=6, label=cat)
    ax.set_title(f"t-SNE — Attack Categories  (β={beta})", fontsize=13)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, markerscale=2)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig("results/clustering_tsne_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("t-SNE (categories) → results/clustering_tsne_predicted.png")

    # ── Plot 3: cluster vs true attack-type confusion matrix ──────────────
    if len(cats_atk) > 0:
        cm_mat = confusion_matrix(cats_atk, cluster_labels,
                                  labels=unique_atk_cats)
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.heatmap(
            cm_mat,
            annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=[f"C{c}" for c in range(k)],
            yticklabels=unique_atk_cats,
        )
        ax.set_title(f"Cluster vs True Attack Type  (β={beta})", fontsize=13)
        ax.set_xlabel("Predicted Cluster"); ax.set_ylabel("True Attack Type")
        plt.tight_layout()
        plt.savefig("results/confusion_matrix_clusters.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("Cluster confusion matrix → results/confusion_matrix_clusters.png")

    # Summary
    print(f"\n{'='*50}")
    print(f"  Purity : {purity:.4f}")
    print(f"  ARI    : {ari:.4f}")
    print(f"  NMI    : {nmi:.4f}")
    print(f"{'='*50}")
    print("Clustering analysis complete.")


if __name__ == "__main__":
    main()
