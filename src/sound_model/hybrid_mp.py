"""
MAPLE diagnostic utility.

Runs matching pursuit on a source file (or all segments of a source) using the
target category dictionary, reports decomposition statistics, and saves hybrid WAVs.

Usage:
    # Single segment
    python src/sound_model/hybrid_mp.py \\
        --source data/processed/segmented/source/orchestra/target_orchestra_seg0000.npy \\
        --target-category instruments \\
        --output-dir outputs/hybrid/orchestra/trial01

    # All segments stitched into one continuous file
    python src/sound_model/hybrid_mp.py \\
        --source data/processed/segmented/source/orchestra/target_orchestra_seg0000.npy \\
        --target-category instruments \\
        --all-segments \\
        --output-dir outputs/hybrid/orchestra/trial01
"""

import argparse
import time
import yaml
import numpy as np
import soundfile as sf
from pathlib import Path
import sys
import os

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.sound_model.maple import build_dictionary, matching_pursuit, reconstruct_from_decomposition


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_atom_files(processed_dir: str, category: str) -> list:
    path = Path(processed_dir) / "segmented" / "dictionaries" / category
    found = []
    for dirpath, _, filenames in os.walk(str(path), followlinks=True):
        for f in filenames:
            if f.endswith(".npy"):
                found.append(Path(dirpath) / f)
    return sorted(found)


def find_all_segments(source_path: Path) -> list:
    """Given seg0000, find seg0000, seg0001, seg0002, ... in same directory."""
    stem = source_path.stem
    # Strip _segNNNN suffix to get base name
    if "_seg" in stem:
        base = stem[: stem.rfind("_seg")]
    else:
        return [source_path]
    parent = source_path.parent
    segs = sorted(parent.glob(f"{base}_seg*.npy"))
    return segs if segs else [source_path]


def crossfade_concat(clips: list, crossfade_samples: int) -> np.ndarray:
    """Concatenate clips with linear crossfade between them."""
    if len(clips) == 1:
        return clips[0]
    fade_out = np.linspace(1.0, 0.0, crossfade_samples)
    fade_in = np.linspace(0.0, 1.0, crossfade_samples)
    result = clips[0].copy()
    for clip in clips[1:]:
        overlap_len = min(crossfade_samples, len(result), len(clip))
        result[-overlap_len:] *= fade_out[:overlap_len]
        result[-overlap_len:] += clip[:overlap_len] * fade_in[:overlap_len]
        result = np.concatenate([result, clip[overlap_len:]])
    return result


def reconstruct_segment(source: np.ndarray, target_dict: np.ndarray, n_atoms: int, sr: int, target_names: list, verbose: bool = True):
    t0 = time.time()
    coefs, indices, positions, residual = matching_pursuit(source, target_dict, n_atoms=n_atoms)
    elapsed = time.time() - t0

    source_norm = np.linalg.norm(source)
    residual_energy = np.linalg.norm(residual)
    explained = 1.0 - (residual_energy / (source_norm + 1e-8))
    unique_atoms = len(set(indices.tolist()))

    if verbose:
        print(f"    MP done in {elapsed:.1f}s | explained={explained*100:.1f}% | unique atoms={unique_atoms}")

    recon = reconstruct_from_decomposition(coefs, indices, target_dict, len(source), positions)
    peak = np.max(np.abs(recon))
    if peak > 1e-8:
        recon /= peak

    return recon.astype(np.float32), residual, explained, coefs, indices, target_names


def run_mp_diagnostic(source_path: str, target_category: str, cfg: dict,
                      n_atoms_override: int = None, output_dir: str = None,
                      all_segments: bool = False):
    proc_dir = cfg["data"]["processed_dir"]
    n_atoms = n_atoms_override if n_atoms_override else cfg["maple"]["n_atoms"]
    sr = cfg["audio"]["sample_rate"]
    crossfade_samples = int(0.05 * sr)  # 50ms crossfade

    target_files = get_atom_files(proc_dir, target_category)
    if not target_files:
        raise FileNotFoundError(f"No dictionary atoms for '{target_category}' in {proc_dir}")

    target_dict, target_names = build_dictionary([str(f) for f in target_files])
    K, atom_len = target_dict.shape
    print(f"  Dictionary : {K} atoms @ {atom_len / sr:.3f}s")

    source_path = Path(source_path)
    if all_segments:
        seg_files = find_all_segments(source_path)
        print(f"  Segments   : {len(seg_files)} files")
    else:
        seg_files = [source_path]

    hybrid_clips = []
    hybrid_residual_clips = []
    all_explained = []

    for i, seg in enumerate(seg_files):
        print(f"  [{i+1}/{len(seg_files)}] {seg.name}")
        source = np.load(str(seg)).astype(np.float64)
        recon, residual, explained, coefs, indices, names = reconstruct_segment(
            source, target_dict, n_atoms, sr, target_names, verbose=True
        )
        all_explained.append(explained)
        hybrid_clips.append(recon)

        res_norm = np.max(np.abs(residual)) + 1e-8
        recon_res = recon + 0.1 * (residual / res_norm).astype(np.float32)
        peak = np.max(np.abs(recon_res))
        if peak > 1e-8:
            recon_res /= peak
        hybrid_residual_clips.append(recon_res.astype(np.float32))

    print(f"\n  Mean explained energy : {np.mean(all_explained)*100:.1f}%")

    # Print top atoms from first segment for reference
    source0 = np.load(str(seg_files[0])).astype(np.float64)
    _, indices0, positions0, _ = matching_pursuit(source0, target_dict, n_atoms=min(10, n_atoms))
    coefs0, _, _, _ = matching_pursuit(source0, target_dict, n_atoms=n_atoms)
    # Re-run to get coefs aligned with indices (already done above, just use first segment stats)

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        base_name = source_path.stem
        if "_seg" in base_name:
            base_name = base_name[: base_name.rfind("_seg")]

        suffix = "__full" if all_segments else f"__{source_path.stem}"

        hybrid = crossfade_concat(hybrid_clips, crossfade_samples)
        sf.write(str(out / f"{base_name}{suffix}__hybrid.wav"), hybrid, sr)

        hybrid_res = crossfade_concat(hybrid_residual_clips, crossfade_samples)
        sf.write(str(out / f"{base_name}{suffix}__hybrid_plus_residual.wav"), hybrid_res, sr)

        # Copy original source audio for easy A/B comparison
        original_wav = Path("data/processed/raw") / source_path.parent.name / f"{base_name}.wav"
        if original_wav.exists():
            import shutil
            shutil.copy(str(original_wav), str(out / f"{base_name}__original.wav"))

        print(f"  Saved WAVs → {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--source", required=True, help="Path to a source .npy segment")
    parser.add_argument("--target-category", required=True)
    parser.add_argument("--n-atoms", type=int, default=None, help="Override config n_atoms")
    parser.add_argument("--output-dir", default=None, help="Save hybrid WAVs here")
    parser.add_argument("--all-segments", action="store_true",
                        help="Process all segments of the source file and stitch into one output")
    args = parser.parse_args()

    cfg = load_config(args.config)

    print(f"\n=== MAPLE: {Path(args.source).stem} → {args.target_category} ===")
    run_mp_diagnostic(
        args.source, args.target_category, cfg,
        n_atoms_override=args.n_atoms,
        output_dir=args.output_dir,
        all_segments=args.all_segments,
    )


if __name__ == "__main__":
    main()
