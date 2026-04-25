"""
Phase 3 — VAE Model.
Encodes Mel-spectrograms to a latent space, decodes back to Mel-spectrograms.

Architecture: Convolutional encoder → (mu, logvar) → reparameterize → z
              → Convolutional decoder → reconstructed Mel-spectrogram

Input shape: (batch, 1, n_mels, T) — treat Mel-spec as a single-channel image.

IMPORTANT: Verify reconstruction quality before doing any latent manipulation.
Run train.py and check that reconstructed Mel-specs are visually close to inputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ConvTransposeBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, last: bool = False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1, bias=False),
        ]
        if last:
            layers.append(nn.Tanh())
        else:
            layers += [nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class AudioVAE(nn.Module):
    """
    VAE for Mel-spectrogram audio.

    Args:
        n_mels: number of mel bins (frequency axis)
        time_frames: number of time frames (time axis)
        latent_dim: size of latent z vector
        channels: list of channel sizes for encoder conv layers
    """

    def __init__(
        self,
        n_mels: int = 128,
        time_frames: int = 87,  # 2s at 22050Hz, hop=512 → ~87 frames
        latent_dim: int = 128,
        channels: list = None,
    ):
        super().__init__()
        if channels is None:
            channels = [32, 64, 128, 256]

        self.n_mels = n_mels
        self.time_frames = time_frames
        self.latent_dim = latent_dim
        self.channels = channels

        # ── Encoder ──
        enc_layers = []
        in_ch = 1
        for out_ch in channels:
            enc_layers.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch
        self.encoder_convs = nn.Sequential(*enc_layers)

        # Figure out flattened size after convolutions
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_mels, time_frames)
            enc_out = self.encoder_convs(dummy)
            self._enc_shape = enc_out.shape[1:]  # (C, H, W)
            self._enc_flat = enc_out.numel()

        self.fc_mu = nn.Linear(self._enc_flat, latent_dim)
        self.fc_logvar = nn.Linear(self._enc_flat, latent_dim)

        # ── Decoder ──
        self.fc_decode = nn.Linear(latent_dim, self._enc_flat)

        dec_layers = []
        rev_channels = list(reversed(channels))
        for i, out_ch in enumerate(rev_channels[1:]):
            dec_layers.append(ConvTransposeBlock(rev_channels[i], out_ch))
        dec_layers.append(ConvTransposeBlock(rev_channels[-1], 1, last=True))
        self.decoder_convs = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (B, 1, n_mels, T) → mu, logvar each (B, latent_dim)"""
        h = self.encoder_convs(x)
        h = h.view(h.size(0), -1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z ~ N(mu, exp(logvar)) using reparameterization trick."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu  # deterministic at inference

    def decode(self, z: torch.Tensor, output_size: Tuple[int, int] = None) -> torch.Tensor:
        """z: (B, latent_dim) → (B, 1, n_mels, T)"""
        h = self.fc_decode(z)
        h = h.view(h.size(0), *self._enc_shape)
        out = self.decoder_convs(h)
        # Interpolate to exact target size if needed (convolution rounding)
        if output_size is not None and (out.shape[2], out.shape[3]) != output_size:
            out = F.interpolate(out, size=output_size, mode="bilinear", align_corners=False)
        return out

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (reconstruction, mu, logvar)"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, output_size=(x.shape[2], x.shape[3]))
        return recon, mu, logvar

    def sample(self, n: int, device: str = "cpu") -> torch.Tensor:
        """Sample n random points from prior N(0,1) and decode."""
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decode(z)


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    VAE loss = reconstruction loss + beta * KL divergence.
    beta=0 at start of training (pure reconstruction), annealed to 1.
    Returns (total_loss, recon_loss, kl_loss)
    """
    recon_loss = F.mse_loss(recon, target, reduction="mean")
    # KL divergence: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total = recon_loss + beta * kl_loss
    return total, recon_loss, kl_loss
