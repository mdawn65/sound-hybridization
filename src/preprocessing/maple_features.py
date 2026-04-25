"""
Sequential pipeline — Step 1.5: MAPLE reconstruction features.

For each source segment:
  1. Build a self-dictionary from overlapping windows of the source
  2. Run matching pursuit → decompose the source into its own atoms
  3. Reconstruct the waveform from those atoms
  4. Compute log-Mel spectrogram of the reconstruction

The resulting mel-specs are the VAE's training inputs.
Reconstructions are cached as .npy waveforms for inspection.

Usage:
    python src/preprocessing/maple_features.py --config configs/config.yaml
"""

import os
import argparse
import yaml
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.sound_model.maple import matching_pursuit


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_source_dict(signal: np.ndarray, atom_len: int, max_atoms: int = 256) -> np.ndarray:
    """
    Build a dictionary from overlapping windows of the source signal.
    stride = atom_len // 2; windows are L2-normalized.
    Dict index i corresponds to window starting at i * stride.
    """
    stride = atom_len // 2
    windows = []
    for start in range(0, len(signal) - atom_len + 1, stride):
        win = signal[start : start + atom_len]
        norm = np.linalg.norm(win)
        if norm > 1e-8:
            windows.append(win / norm)
    if not windows:
        win = signal[:atom_len]
        norm = np.linalg.norm(win)
        windows = [win / (norm + 1e-8)]
    return np.stack(windows[:max_atoms], axis=0)


def maple_self_reconstruct(signal: np.ndarray, atom_len: int, n_atoms: int) -> np.ndarray:
    """
    Decompose a signal with its own self-derived dictionary,
    then reconstruct using the matching pursuit coefficients.

    Atom index i maps to position i * (atom_len // 2) in the signal,
    so reconstruction places each atom at its known source position.
    """
    source_dict = build_source_dict(signal, atom_len)
    coefs, indices, positions, residual = matching_pursuit(signal, source_dict, n_atoms=n_atoms)

    recon = np.zeros(len(signal), dtype=np.float64)
    for coef, idx, pos in zip(coefs, indices, positions):
        recon[pos : pos + atom_len] += coef * source_dict[idx]

    recon += 0.1 * residual
    peak = np.max(np.abs(recon))
    if peak > 1e-8:
        recon /= peak
    return recon.astype(np.float32)


def extract_maple_mel(input_dir: str, output_dir: str, cfg: dict) -> int:
    """
    For each source .npy segment: MAPLE self-reconstruct → log-Mel.
    Saves:
      output_dir/mel/<rel_path>.npy   — log-Mel of reconstruction (VAE input)
      output_dir/recon/<rel_path>.npy — reconstructed waveform (for inspection)
    """
    acfg = cfg["audio"]
    maple_cfg = cfg["maple"]
    sr = acfg["sample_rate"]
    atom_len = int(acfg["dict_atom_length_sec"] * sr)
    n_atoms = maple_cfg["n_atoms"]

    input_path = Path(input_dir)
    mel_out = Path(output_dir) / "mel"
    recon_out = Path(output_dir) / "recon"
    mel_out.mkdir(parents=True, exist_ok=True)
    recon_out.mkdir(parents=True, exist_ok=True)

    found = []
    for dirpath, _, filenames in os.walk(str(input_path), followlinks=True):
        for f in filenames:
            if f.endswith(".npy"):
                found.append(Path(dirpath) / f)
    files = found
    if not files:
        print(f"  No .npy files in {input_dir}")
        return 0

    for file in tqdm(files, desc="MAPLE recon + mel"):
        signal = np.load(str(file)).astype(np.float64)
        rel = file.relative_to(input_path)

        recon = maple_self_reconstruct(signal, atom_len, n_atoms)

        recon_file = recon_out / rel
        recon_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(recon_file), recon)

        mel = librosa.feature.melspectrogram(
            y=recon, sr=sr,
            n_fft=acfg["n_fft"],
            hop_length=acfg["hop_length"],
            n_mels=acfg["n_mels"],
        )
        log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)

        mel_file = mel_out / rel
        mel_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(mel_file), log_mel)

    return len(files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    proc_dir = cfg["data"]["processed_dir"]
    source_seg_dir = proc_dir + "/segmented/source"
    output_dir = proc_dir + "/features/maple_recon"

    print("=== MAPLE self-reconstruction + mel extraction ===")
    print(f"  Input:  {source_seg_dir}")
    print(f"  Output: {output_dir}")
    n = extract_maple_mel(source_seg_dir, output_dir, cfg)
    print(f"  Processed {n} source segments")
    print("Done.")


if __name__ == "__main__":
    main()
