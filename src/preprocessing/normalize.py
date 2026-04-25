"""
Phase 1 — Normalize raw audio files.
Resamples to mono at target sample rate, normalizes amplitude to [-1, 1].
Saves processed .npy files (waveform) and .wav files to processed_dir.

Usage:
    python src/preprocessing/normalize.py --config configs/config.yaml
"""

import os
import argparse
import yaml
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm


def find_audio_files(root: Path, extensions: set) -> list:
    """Recursively find audio files, following symlinks."""
    found = []
    for dirpath, _, filenames in os.walk(str(root), followlinks=True):
        for f in filenames:
            if Path(f).suffix.lower() in extensions:
                found.append(Path(dirpath) / f)
    return found


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def normalize_audio(file_path: str, sample_rate: int, mono: bool = True) -> np.ndarray:
    """Load and normalize a single audio file."""
    audio, sr = librosa.load(file_path, sr=sample_rate, mono=mono)
    # Peak normalize to [-1, 1]
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
    return audio


def process_directory(input_dir: str, output_dir: str, cfg: dict, subdir: str = "") -> int:
    """Recursively normalize all audio files in input_dir."""
    audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif", ".m4a"}
    sr = cfg["audio"]["sample_rate"]
    mono = cfg["audio"]["mono"]

    input_path = Path(input_dir)
    output_path = Path(output_dir)
    if subdir:
        input_path = input_path / subdir
        output_path = output_path / subdir
    output_path.mkdir(parents=True, exist_ok=True)

    files = find_audio_files(input_path, audio_extensions)
    if not files:
        print(f"  No audio files found in {input_path}")
        return 0

    processed = 0
    for file in tqdm(files, desc=f"Normalizing {subdir or input_dir}"):
        try:
            audio = normalize_audio(str(file), sr, mono)
            rel = file.relative_to(input_path)
            out_wav = output_path / rel.with_suffix(".wav")
            out_npy = output_path / rel.with_suffix(".npy")
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_wav), audio, sr)
            np.save(str(out_npy), audio)
            processed += 1
        except Exception as e:
            print(f"  ERROR processing {file}: {e}")

    return processed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    raw_dir = cfg["data"]["raw_dir"]
    dict_dir = cfg["data"]["dict_dir"]
    proc_dir = cfg["data"]["processed_dir"]

    print("=== Normalizing raw audio ===")
    n = process_directory(raw_dir, proc_dir + "/raw", cfg)
    print(f"  Processed {n} raw files")

    print("=== Normalizing dictionary audio ===")
    for category in cfg["data"]["categories"]:
        n = process_directory(dict_dir, proc_dir + "/dictionaries", cfg, subdir=category)
        print(f"  [{category}] Processed {n} files")

    print("Done.")


if __name__ == "__main__":
    main()
