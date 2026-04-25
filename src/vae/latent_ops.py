"""
Phase 3/4 — Latent Space Operations.
Functions for manipulating the VAE's latent space to produce hybrid sounds.

Key operations:
  - interpolation: lerp/slerp between source z and target z
  - arithmetic: z_hybrid = z_source + alpha * (z_target_mean - z_source)
  - style transfer: replace style dimensions of source with target
"""

import torch
import numpy as np
from typing import List


def encode_batch(model, mel_specs: torch.Tensor, device: str = "cpu") -> tuple:
    """
    Encode a batch of Mel-spectrograms to (mu, logvar).
    mel_specs: (B, 1, n_mels, T)
    """
    model.eval()
    with torch.no_grad():
        mel_specs = mel_specs.to(device)
        mu, logvar = model.encode(mel_specs)
    return mu.cpu(), logvar.cpu()


def get_category_mean(model, mel_files: List[str], device: str = "cpu") -> torch.Tensor:
    """
    Compute the mean latent vector for a set of audio files (a sound category).
    Returns: (1, latent_dim) mean z
    """
    import numpy as np
    zs = []
    for f in mel_files:
        mel = np.load(f).astype(np.float32)
        mel = (mel + 80.0) / 80.0 * 2 - 1
        mel = np.clip(mel, -1, 1)
        x = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)
        with torch.no_grad():
            mu, _ = model.encode(x)
        zs.append(mu.cpu())
    return torch.mean(torch.cat(zs, dim=0), dim=0, keepdim=True)


def linear_interpolate(z_a: torch.Tensor, z_b: torch.Tensor, steps: int = 10) -> torch.Tensor:
    """
    Linear interpolation between two latent vectors.
    Returns: (steps, latent_dim) — includes endpoints
    """
    alphas = torch.linspace(0, 1, steps)
    return torch.stack([z_a + a * (z_b - z_a) for a in alphas], dim=0).squeeze(1)


def slerp(z_a: torch.Tensor, z_b: torch.Tensor, steps: int = 10) -> torch.Tensor:
    """
    Spherical linear interpolation — better for latent spaces.
    Returns: (steps, latent_dim)
    """
    z_a_n = z_a / (torch.norm(z_a) + 1e-8)
    z_b_n = z_b / (torch.norm(z_b) + 1e-8)
    dot = torch.clamp(torch.dot(z_a_n.flatten(), z_b_n.flatten()), -1, 1)
    omega = torch.acos(dot)

    results = []
    for t in torch.linspace(0, 1, steps):
        if torch.abs(omega) < 1e-6:
            z = z_a + t * (z_b - z_a)
        else:
            z = (torch.sin((1 - t) * omega) * z_a + torch.sin(t * omega) * z_b) / torch.sin(omega)
        results.append(z)
    return torch.stack(results, dim=0).squeeze(1)


def latent_add(z_source: torch.Tensor, z_target_mean: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """
    z_hybrid = z_source + alpha * z_target_mean
    Simple vector arithmetic in latent space.
    """
    return z_source + alpha * z_target_mean


def style_transfer(
    z_source: torch.Tensor,
    z_target: torch.Tensor,
    style_dims: List[int] = None,
    alpha: float = 1.0,
) -> torch.Tensor:
    """
    Replace `style_dims` of z_source with (alpha-weighted) values from z_target.
    If style_dims is None, replaces all dimensions (full style transfer).
    """
    z_hybrid = z_source.clone()
    if style_dims is None:
        z_hybrid = (1 - alpha) * z_source + alpha * z_target
    else:
        for d in style_dims:
            z_hybrid[:, d] = (1 - alpha) * z_source[:, d] + alpha * z_target[:, d]
    return z_hybrid
