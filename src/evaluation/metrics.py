"""
Phase 5 — Evaluation Metrics.
Measures:
  1. Mel-spectrogram L1/MSE loss (reconstruction fidelity)
  2. MFCC distance (timbral similarity)
  3. CLAP embedding cosine similarity (semantic similarity to source/target)
  4. Comparison: VAE hybrid vs MAPLE hybrid

Usage:
    python src/evaluation/metrics.py \\
        --config configs/config.yaml \\
        --source path/to/source.wav \\
        --hybrid path/to/hybrid.wav \\
        --target-category birds
"""

import argparse
import yaml
import numpy as np
import librosa
from pathlib import Path
from typing import Dict, Optional
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_audio(path: str, sr: int) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sr, mono=True)
    return audio


def mel_distance(audio_a: np.ndarray, audio_b: np.ndarray, cfg: dict) -> float:
    """L1 distance between log-Mel spectrograms (lower = more similar)."""
    acfg = cfg["audio"]
    def mel(a):
        m = librosa.feature.melspectrogram(
            y=a, sr=acfg["sample_rate"], n_fft=acfg["n_fft"],
            hop_length=acfg["hop_length"], n_mels=acfg["n_mels"]
        )
        return librosa.power_to_db(m, ref=np.max)

    m_a, m_b = mel(audio_a), mel(audio_b)
    min_t = min(m_a.shape[1], m_b.shape[1])
    return float(np.mean(np.abs(m_a[:, :min_t] - m_b[:, :min_t])))


def mfcc_distance(audio_a: np.ndarray, audio_b: np.ndarray, cfg: dict) -> float:
    """Mean MFCC L2 distance (measures timbral difference)."""
    acfg = cfg["audio"]
    def mfcc(a):
        return librosa.feature.mfcc(
            y=a, sr=acfg["sample_rate"], n_mfcc=acfg["n_mfcc"],
            n_fft=acfg["n_fft"], hop_length=acfg["hop_length"]
        )
    m_a, m_b = mfcc(audio_a), mfcc(audio_b)
    min_t = min(m_a.shape[1], m_b.shape[1])
    return float(np.mean(np.linalg.norm(m_a[:, :min_t] - m_b[:, :min_t], axis=0)))


def spectral_centroid_diff(audio_a: np.ndarray, audio_b: np.ndarray, cfg: dict) -> float:
    """Mean difference in spectral centroid (brightness measure)."""
    acfg = cfg["audio"]
    def centroid(a):
        return librosa.feature.spectral_centroid(
            y=a, sr=acfg["sample_rate"], hop_length=acfg["hop_length"]
        )[0]
    c_a, c_b = centroid(audio_a), centroid(audio_b)
    min_t = min(len(c_a), len(c_b))
    return float(np.mean(np.abs(c_a[:min_t] - c_b[:min_t])))


def clap_similarity(audio_a_path: str, audio_b_path: str) -> Optional[float]:
    """
    Cosine similarity between CLAP embeddings.
    Requires: pip install laion-clap
    Returns None if CLAP is not installed.
    """
    try:
        import laion_clap
        model = laion_clap.CLAP_Module(enable_fusion=False)
        model.load_ckpt()
        emb_a = model.get_audio_embedding_from_filelist([audio_a_path])
        emb_b = model.get_audio_embedding_from_filelist([audio_b_path])
        cos_sim = np.dot(emb_a[0], emb_b[0]) / (
            np.linalg.norm(emb_a[0]) * np.linalg.norm(emb_b[0]) + 1e-8
        )
        return float(cos_sim)
    except ImportError:
        return None


def evaluate_hybrid(
    source_path: str,
    hybrid_path: str,
    target_paths: list,
    cfg: dict,
    use_clap: bool = False,
) -> Dict[str, float]:
    """
    Full evaluation of a hybrid audio against source and target.

    Returns dict with:
      - mel_dist_to_source: how much mel changed (lower = closer to source)
      - mfcc_dist_to_source: timbral change from source (lower = closer to source)
      - mfcc_dist_to_target: timbral distance from target mean (lower = more target-like)
      - spectral_centroid_shift: how much brightness changed
      - clap_sim_source: semantic similarity to source (if CLAP available)
      - clap_sim_target: semantic similarity to a target example (if CLAP available)
    """
    sr = cfg["audio"]["sample_rate"]
    src = load_audio(source_path, sr)
    hyb = load_audio(hybrid_path, sr)
    tgts = [load_audio(p, sr) for p in target_paths[:5]]  # use up to 5 target examples

    results = {}
    results["mel_dist_to_source"] = mel_distance(src, hyb, cfg)
    results["mfcc_dist_to_source"] = mfcc_distance(src, hyb, cfg)
    results["mfcc_dist_to_target_mean"] = float(
        np.mean([mfcc_distance(hyb, t, cfg) for t in tgts])
    )
    results["spectral_centroid_shift"] = spectral_centroid_diff(src, hyb, cfg)

    if use_clap:
        clap_src = clap_similarity(source_path, hybrid_path)
        clap_tgt = clap_similarity(target_paths[0], hybrid_path) if target_paths else None
        if clap_src is not None:
            results["clap_sim_source"] = clap_src
        if clap_tgt is not None:
            results["clap_sim_target"] = clap_tgt

    return results


def print_results(results: dict, label: str = ""):
    print(f"\n{'='*50}")
    if label:
        print(f"  {label}")
    print(f"{'='*50}")
    for k, v in results.items():
        print(f"  {k:<35} {v:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--source", required=True, help="Source audio .wav")
    parser.add_argument("--hybrid", required=True, help="Hybrid audio .wav to evaluate")
    parser.add_argument("--target-dir", help="Directory of target audio .wav files")
    parser.add_argument("--clap", action="store_true", help="Use CLAP embeddings (requires laion-clap)")
    args = parser.parse_args()

    cfg = load_config(args.config)

    target_paths = []
    if args.target_dir:
        target_paths = sorted(Path(args.target_dir).rglob("*.wav"))[:10]
        target_paths = [str(p) for p in target_paths]

    results = evaluate_hybrid(
        source_path=args.source,
        hybrid_path=args.hybrid,
        target_paths=target_paths,
        cfg=cfg,
        use_clap=args.clap,
    )
    print_results(results, label=f"Hybrid: {args.hybrid}")


if __name__ == "__main__":
    main()
