"""
Phase 1 — Feature extraction.
Converts segmented waveforms to Mel-spectrograms and MFCCs.
These are the inputs to the VAE and comparison metrics.

Usage:
    python src/preprocessing/features.py --config configs/config.yaml
"""

import os
import argparse
import yaml
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm


def find_npy_files(root: Path) -> list:
    found = []
    for dirpath, _, filenames in os.walk(str(root), followlinks=True):
        for f in filenames:
            if f.endswith(".npy"):
                found.append(Path(dirpath) / f)
    return found


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def waveform_to_melspec(audio: np.ndarray, sr: int, n_fft: int, hop_length: int, n_mels: int) -> np.ndarray:
    """
    Returns log-Mel spectrogram, shape (n_mels, T).
    Log is applied for perceptual relevance and numerical stability.
    """
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)


def waveform_to_mfcc(audio: np.ndarray, sr: int, n_mfcc: int, n_fft: int, hop_length: int) -> np.ndarray:
    """Returns MFCCs, shape (n_mfcc, T)."""
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
    return mfcc.astype(np.float32)


def extract_features_dir(input_dir: str, output_dir: str, cfg: dict):
    """Extract both Mel and MFCC features for all .npy waveform files."""
    sr = cfg["audio"]["sample_rate"]
    n_fft = cfg["audio"]["n_fft"]
    hop = cfg["audio"]["hop_length"]
    n_mels = cfg["audio"]["n_mels"]
    n_mfcc = cfg["audio"]["n_mfcc"]

    input_path = Path(input_dir)
    mel_out = Path(output_dir) / "mel"
    mfcc_out = Path(output_dir) / "mfcc"
    mel_out.mkdir(parents=True, exist_ok=True)
    mfcc_out.mkdir(parents=True, exist_ok=True)

    files = find_npy_files(input_path)
    if not files:
        print(f"  No .npy files in {input_dir}")
        return

    for file in tqdm(files, desc=f"Extracting features from {input_dir}"):
        audio = np.load(str(file))
        rel = file.relative_to(input_path)

        mel = waveform_to_melspec(audio, sr, n_fft, hop, n_mels)
        mfcc = waveform_to_mfcc(audio, sr, n_mfcc, n_fft, hop)

        mel_file = mel_out / rel
        mfcc_file = mfcc_out / rel
        mel_file.parent.mkdir(parents=True, exist_ok=True)
        mfcc_file.parent.mkdir(parents=True, exist_ok=True)

        np.save(str(mel_file), mel)
        np.save(str(mfcc_file), mfcc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    proc_dir = cfg["data"]["processed_dir"]

    print("=== Extracting source features ===")
    extract_features_dir(proc_dir + "/segmented/source", proc_dir + "/features/source", cfg)

    print("=== Extracting dictionary features ===")
    for category in cfg["data"]["categories"]:
        extract_features_dir(
            proc_dir + f"/segmented/dictionaries/{category}",
            proc_dir + f"/features/dictionaries/{category}",
            cfg,
        )

    print("Done.")


if __name__ == "__main__":
    main()
