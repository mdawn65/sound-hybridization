"""
Phase 1 — Segment normalized audio into fixed-length clips.
Source clips → target_length_sec (padded with silence or trimmed).
Dictionary atoms → dict_atom_length_sec (same treatment).

Usage:
    python src/preprocessing/segment.py --config configs/config.yaml
"""

import os
import argparse
import yaml
import numpy as np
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


def pad_or_trim(audio: np.ndarray, target_len: int) -> np.ndarray:
    """Pad with silence or trim to exactly target_len samples."""
    if len(audio) >= target_len:
        return audio[:target_len]
    pad = target_len - len(audio)
    return np.pad(audio, (0, pad), mode="constant")


def segment_into_chunks(audio: np.ndarray, chunk_len: int, hop_len: int = None) -> list:
    """
    Split audio into non-overlapping chunks of chunk_len samples.
    If audio is shorter than chunk_len, returns a single padded chunk.
    hop_len defaults to chunk_len (no overlap).
    """
    if hop_len is None:
        hop_len = chunk_len

    if len(audio) < chunk_len:
        return [pad_or_trim(audio, chunk_len)]

    chunks = []
    for start in range(0, len(audio) - chunk_len + 1, hop_len):
        chunks.append(audio[start : start + chunk_len])
    return chunks


def process_npy_files(
    input_dir: str,
    output_dir: str,
    target_len: int,
    mode: str = "pad",
    hop_len: int = None,
):
    """
    Process all .npy audio files in input_dir.
    mode="pad"     → single fixed-length clip per file (first target_len samples)
    mode="segment" → multiple chunks per file, spaced hop_len samples apart
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    files = find_npy_files(input_path)
    if not files:
        print(f"  No .npy files in {input_dir}")
        return 0

    total = 0
    for file in tqdm(files, desc=f"Segmenting {input_dir}"):
        audio = np.load(str(file))
        rel = file.relative_to(input_path)

        if mode == "pad":
            out = pad_or_trim(audio, target_len)
            out_path = output_path / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(out_path), out)
            total += 1
        elif mode == "segment":
            chunks = segment_into_chunks(audio, target_len, hop_len=hop_len)
            stem = rel.with_suffix("")
            for i, chunk in enumerate(chunks):
                out_path = output_path / f"{stem}_seg{i:04d}.npy"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(str(out_path), chunk)
            total += len(chunks)

    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    sr = cfg["audio"]["sample_rate"]
    target_len = int(cfg["audio"]["target_length_sec"] * sr)
    atom_len = int(cfg["audio"]["dict_atom_length_sec"] * sr)
    hop_sec = cfg["audio"].get("dict_hop_sec", None)
    dict_hop_len = int(hop_sec * sr) if hop_sec else atom_len
    proc_dir = cfg["data"]["processed_dir"]

    print(f"=== Segmenting source audio → {cfg['audio']['target_length_sec']}s chunks ===")
    n = process_npy_files(proc_dir + "/raw", proc_dir + "/segmented/source", target_len, mode="segment")
    print(f"  Created {n} source segments")

    hop_desc = f"{hop_sec}s hop" if hop_sec else "first chunk only"
    print(f"=== Segmenting dictionary atoms → {cfg['audio']['dict_atom_length_sec']}s ({hop_desc}) ===")
    for category in cfg["data"]["categories"]:
        n = process_npy_files(
            proc_dir + f"/dictionaries/{category}",
            proc_dir + f"/segmented/dictionaries/{category}",
            atom_len,
            mode="segment",
            hop_len=dict_hop_len,
        )
        print(f"  [{category}] {n} atoms")

    print("Done.")


if __name__ == "__main__":
    main()
