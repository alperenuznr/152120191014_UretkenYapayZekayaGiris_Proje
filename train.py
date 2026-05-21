"""
train.py — Train Beta-VAE models for network traffic anomaly detection.

Usage
-----
# Train all three betas (1, 4, 8):
python train.py --data_path data/datasets/

# Train a single beta:
python train.py --data_path data/datasets/ --beta 8 --epochs 100
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.loader import UNSWDataLoader
from model.beta_vae import BetaVAE

torch.manual_seed(42)
np.random.seed(42)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _batch_to_tensor(batch, device):
    """Handle loaders that return (x,) or (x, label)."""
    x = batch[0] if isinstance(batch, (list, tuple)) else batch
    return x.to(device)


def train_epoch(model: BetaVAE, loader, optimizer, device):
    model.train()
    totals = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    n = 0
    for batch in loader:
        x = _batch_to_tensor(batch, device)
        optimizer.zero_grad()
        x_recon, mu, log_var = model(x)
        loss, recon, kl = model.loss_function(x, x_recon, mu, log_var)
        loss.backward()
        optimizer.step()
        totals["loss"] += loss.item()
        totals["recon"] += recon.item()
        totals["kl"] += kl.item()
        n += 1
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def val_epoch(model: BetaVAE, loader, device):
    model.eval()
    totals = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    n = 0
    for batch in loader:
        x = _batch_to_tensor(batch, device)
        x_recon, mu, log_var = model(x)
        loss, recon, kl = model.loss_function(x, x_recon, mu, log_var)
        totals["loss"] += loss.item()
        totals["recon"] += recon.item()
        totals["kl"] += kl.item()
        n += 1
    return {k: v / n for k, v in totals.items()}


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train_model(beta: float, train_loader, val_loader, input_dim: int, args, device):
    print(f"\n{'='*62}")
    print(f"  Training Beta-VAE   beta={beta}   input_dim={input_dim}")
    print(f"{'='*62}")

    model = BetaVAE(input_dim=input_dim, latent_dim=16, beta=beta).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    history = {k: [] for k in ("train_loss", "val_loss", "recon_loss", "kl_loss")}
    best_val = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        tr = train_epoch(model, train_loader, optimizer, device)
        va = val_epoch(model, val_loader, device)
        scheduler.step(va["loss"])

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(va["loss"])
        history["recon_loss"].append(tr["recon"])
        history["kl_loss"].append(tr["kl"])

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train={tr['loss']:.6f}  val={va['loss']:.6f} | "
            f"recon={tr['recon']:.6f}  kl={tr['kl']:.6f} | "
            f"lr={lr_now:.6f}"
        )

        if va["loss"] < best_val:
            best_val = va["loss"]
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f"  Early stopping at epoch {epoch} (no val improvement for 10 epochs)")
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Persist model
    os.makedirs("models", exist_ok=True)
    save_path = f"models/beta_vae_beta{int(beta)}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "latent_dim": 16,
            "beta": beta,
        },
        save_path,
    )
    print(f"  Model saved → {save_path}")

    # Save training curves
    os.makedirs("results", exist_ok=True)
    _save_training_plot(history, beta)

    return model, history


def _save_training_plot(history: dict, beta: float):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Val")
    axes[0].set_title(f"Total Loss  (β={beta})")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["recon_loss"], color="darkorange", label="Recon")
    axes[1].set_title(f"Reconstruction Loss  (β={beta})")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, history["kl_loss"], color="seagreen", label="KL")
    axes[2].set_title(f"KL Divergence  (β={beta})")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"results/training_curves_beta{int(beta)}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training curves → {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train Beta-VAE models for network anomaly detection"
    )
    parser.add_argument(
        "--data_path", type=str, default="data/datasets/",
        help="Directory containing UNSW-NB15 CSV files",
    )
    parser.add_argument(
        "--beta", type=float, default=None,
        help="Single beta value to train. Omit to train beta=1, 4, 8.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs")
    parser.add_argument("--batch_size", type=int, default=256, help="Mini-batch size")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    loader = UNSWDataLoader(data_path=args.data_path, batch_size=args.batch_size)
    train_loader, val_loader, _, data_info = loader.load()
    input_dim = data_info["input_dim"]

    betas = [args.beta] if args.beta is not None else [1.0, 4.0, 8.0]

    for beta in betas:
        train_model(beta, train_loader, val_loader, input_dim, args, device)

    print("\nAll models trained successfully.")


if __name__ == "__main__":
    main()
