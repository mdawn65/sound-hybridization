"""
Phase 3 — VAE Training.
Trains the AudioVAE on Mel-spectrograms extracted from preprocessed audio.

Key milestone: reconstruction MSE < config threshold before moving to hybridization.
Check this by looking at 'recon_loss' in the training log — it should drop steadily.

Usage:
    python src/vae/train.py --config configs/config.yaml
"""

import argparse
import yaml
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.vae.model import AudioVAE, vae_loss


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class MelDataset(Dataset):
    """Dataset of Mel-spectrogram .npy files."""

    def __init__(self, mel_dirs: list, fixed_time: int = None):
        self.files = []
        for d in mel_dirs:
            self.files.extend(sorted(Path(d).rglob("*.npy")))
        if not self.files:
            raise ValueError(f"No .npy files found in {mel_dirs}")
        self.fixed_time = fixed_time
        # Infer shape from first file
        sample = np.load(self.files[0])
        self.n_mels, self.time_frames = sample.shape
        if fixed_time:
            self.time_frames = fixed_time

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        mel = np.load(self.files[idx]).astype(np.float32)
        # Normalize to [-1, 1] range (log-mel is in dB, typically -80 to 0)
        mel = (mel + 80.0) / 80.0 * 2 - 1
        mel = np.clip(mel, -1, 1)
        if self.fixed_time:
            if mel.shape[1] >= self.fixed_time:
                mel = mel[:, : self.fixed_time]
            else:
                pad = self.fixed_time - mel.shape[1]
                mel = np.pad(mel, ((0, 0), (0, pad)), mode="constant", constant_values=-1)
        return torch.from_numpy(mel).unsqueeze(0)  # (1, n_mels, T)


def get_beta(epoch: int, beta_start: float, beta_end: float, anneal_epochs: int) -> float:
    """Linear KL annealing schedule."""
    if anneal_epochs <= 0:
        return beta_end
    progress = min(epoch / anneal_epochs, 1.0)
    return beta_start + (beta_end - beta_start) * progress


def train(cfg: dict):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training on: {device}")

    proc_dir = cfg["data"]["processed_dir"]
    # Sequential pipeline: VAE trains on mel-specs of MAPLE self-reconstructions,
    # not raw audio. Run src/preprocessing/maple_features.py first.
    mel_dirs = [proc_dir + "/features/maple_recon/mel"]

    vcfg = cfg["vae"]
    tcfg = cfg["training"]
    acfg = cfg["audio"]

    # Compute expected time frames
    time_frames = int(acfg["target_length_sec"] * acfg["sample_rate"] / acfg["hop_length"]) + 1

    dataset = MelDataset(mel_dirs, fixed_time=time_frames)
    print(f"Dataset: {len(dataset)} samples, shape (1, {dataset.n_mels}, {dataset.time_frames})")

    test_size = max(1, int(0.1 * len(dataset)))
    val_size = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size - test_size
    train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])
    print(f"Split: {train_size} train / {val_size} val / {test_size} test")

    train_loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=tcfg["batch_size"], shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=tcfg["batch_size"], shuffle=False, num_workers=2)

    model = AudioVAE(
        n_mels=dataset.n_mels,
        time_frames=dataset.time_frames,
        latent_dim=vcfg["latent_dim"],
        channels=vcfg["encoder_channels"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    ckpt_dir = Path(tcfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "recon_loss": [], "kl_loss": [], "test_loss": []}
    best_val = float("inf")

    for epoch in range(1, tcfg["epochs"] + 1):
        beta = get_beta(epoch, vcfg["beta_start"], vcfg["beta_end"], vcfg["beta_anneal_epochs"])

        # ── Train ──
        model.train()
        train_losses = []
        for batch in train_loader:
            x = batch.to(device)
            recon, mu, logvar = model(x)
            loss, rl, kl = vae_loss(recon, x, mu, logvar, beta=beta)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append((loss.item(), rl.item(), kl.item()))

        # ── Validate ──
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch.to(device)
                recon, mu, logvar = model(x)
                loss, rl, kl = vae_loss(recon, x, mu, logvar, beta=beta)
                val_losses.append((loss.item(), rl.item(), kl.item()))

        avg_train = np.mean([l[0] for l in train_losses])
        avg_val = np.mean([l[0] for l in val_losses])
        avg_recon = np.mean([l[1] for l in val_losses])
        avg_kl = np.mean([l[2] for l in val_losses])

        # ── Test (every 10 epochs) ──
        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            test_losses = []
            with torch.no_grad():
                for batch in test_loader:
                    x = batch.to(device)
                    recon, mu, logvar = model(x)
                    loss, rl, kl = vae_loss(recon, x, mu, logvar, beta=beta)
                    test_losses.append(loss.item())
            avg_test = np.mean(test_losses)
        else:
            avg_test = history["test_loss"][-1] if history["test_loss"] else float("nan")

        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["recon_loss"].append(avg_recon)
        history["kl_loss"].append(avg_kl)
        history["test_loss"].append(avg_test)

        scheduler.step(avg_val)

        converged = avg_recon < tcfg["reconstruction_threshold"]
        flag = " ← CONVERGED" if converged else ""

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d} | train={avg_train:.4f} val={avg_val:.4f} "
                f"test={avg_test:.4f} recon={avg_recon:.4f} kl={avg_kl:.4f} beta={beta:.3f}{flag}"
            )

        if avg_val < best_val:
            best_val = avg_val
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(), "config": cfg, "val_loss": avg_val},
                ckpt_dir / "best.pt",
            )

        if epoch % tcfg["checkpoint_every"] == 0:
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(), "config": cfg},
                ckpt_dir / f"epoch_{epoch:04d}.pt",
            )
            save_loss_plot(history, ckpt_dir / "training_loss.png")

    print(f"\nBest val loss: {best_val:.4f}")
    print(f"Checkpoint saved to {ckpt_dir / 'best.pt'}")
    save_loss_plot(history, ckpt_dir / "training_loss.png")


def save_loss_plot(history: dict, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="train")
    ax1.plot(history["val_loss"], label="val")
    ax1.plot(history["test_loss"], label="test", linestyle="--")
    ax1.set_title("Total loss")
    ax1.legend()
    ax2.plot(history["recon_loss"], label="reconstruction")
    ax2.plot(history["kl_loss"], label="KL")
    ax2.set_title("Loss components")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
