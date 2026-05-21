import torch
import torch.nn as nn
import torch.nn.functional as F


class BetaVAE(nn.Module):
    """
    Beta-VAE for unsupervised anomaly detection on network traffic.

    Loss: E[log p(x|z)] - beta * KL(q(z|x) || p(z))
         = reconstruction_loss + beta * kl_loss

    Parameters
    ----------
    input_dim   : number of input features
    latent_dim  : dimensionality of the latent space (default 16)
    beta        : KL weight; larger beta encourages disentanglement (default 1.0)
    """

    def __init__(self, input_dim: int, latent_dim: int = 16, beta: float = 1.0):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.beta = beta

        # Encoder backbone
        self.enc_fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        self.mu_layer = nn.Linear(32, latent_dim)
        self.log_var_layer = nn.Linear(32, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
            nn.Sigmoid(),
        )

    # ------------------------------------------------------------------
    # Forward components
    # ------------------------------------------------------------------

    def encode(self, x: torch.Tensor):
        h = self.enc_fc(x)
        return self.mu_layer(h), self.log_var_layer(h)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu  # deterministic at inference

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decode(z)
        return x_recon, mu, log_var

    # ------------------------------------------------------------------
    # Loss and anomaly scoring
    # ------------------------------------------------------------------

    def loss_function(self, x, x_recon, mu, log_var):
        """
        Returns total_loss, recon_loss, kl_loss (all scalar tensors).
        """
        recon_loss = F.mse_loss(x_recon, x, reduction="mean")
        kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
        total_loss = recon_loss + self.beta * kl_loss
        return total_loss, recon_loss, kl_loss

    @torch.no_grad()
    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample MSE reconstruction error (model must be in eval mode)."""
        x_recon, _, _ = self.forward(x)
        return F.mse_loss(x_recon, x, reduction="none").mean(dim=1)
