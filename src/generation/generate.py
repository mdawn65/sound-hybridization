"""
Sequential pipeline — Hybrid Audio Generation.

Full pipeline per output step:
  1. Source .npy → MAPLE self-reconstruction (source structure captured)
  2. MAPLE recon → log-Mel → VAE encode → z_source
  3. Target dictionary atoms → VAE encode each → z_target_mean
  4. Interpolate: z_source → z_target_mean  (slerp or lerp, N steps)
  5. Each z' → VAE decode → log-Mel → Griffin-Lim → waveform
  6. Waveform → MAPLE with target dictionary → hybrid audio

Usage:
    python src/generation/generate.py \\
        --config configs/config.yaml \\
        --checkpoint outputs/checkpoints/best.pt \\
        --source data/processed/segmented/source/violin_seg0000.npy \\
        --target-category birds \\
        --mode slerp --steps 10
"""

import argparse
import yaml
import numpy as np
import torch
import librosa
import soundfile as sf
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.vae.model import AudioVAE
from src.vae.latent_ops import linear_interpolate, slerp
from src.sound_model.maple import matching_pursuit, build_dictionary
from src.preprocessing.maple_features import build_source_dict, maple_self_reconstruct


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(checkpoint_path: str, device: str) -> tuple:
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    vcfg = cfg["vae"]
    acfg = cfg["audio"]
    time_frames = int(acfg["target_length_sec"] * acfg["sample_rate"] / acfg["hop_length"]) + 1
    model = AudioVAE(
        n_mels=acfg["n_mels"],
        time_frames=time_frames,
        latent_dim=vcfg["latent_dim"],
        channels=vcfg["encoder_channels"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, cfg


def waveform_to_mel_tensor(signal: np.ndarray, cfg: dict, time_frames: int) -> torch.Tensor:
    """Waveform → normalized log-Mel → (1, 1, n_mels, T) tensor."""
    acfg = cfg["audio"]
    mel = librosa.feature.melspectrogram(
        y=signal.astype(np.float32), sr=acfg["sample_rate"],
        n_fft=acfg["n_fft"], hop_length=acfg["hop_length"], n_mels=acfg["n_mels"],
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    log_mel = (log_mel + 80.0) / 80.0 * 2 - 1
    log_mel = np.clip(log_mel, -1, 1)
    if log_mel.shape[1] >= time_frames:
        log_mel = log_mel[:, :time_frames]
    else:
        log_mel = np.pad(log_mel, ((0, 0), (0, time_frames - log_mel.shape[1])), constant_values=-1)
    return torch.from_numpy(log_mel).unsqueeze(0).unsqueeze(0)  # (1, 1, n_mels, T)


def mel_tensor_to_audio(mel_np: np.ndarray, cfg: dict) -> np.ndarray:
    """Normalized log-Mel array → waveform via Griffin-Lim."""
    acfg = cfg["audio"]
    mel_db = (mel_np + 1) / 2 * 80.0 - 80.0
    mel_power = librosa.db_to_power(mel_db)
    audio = librosa.feature.inverse.mel_to_audio(
        mel_power, sr=acfg["sample_rate"],
        n_fft=acfg["n_fft"], hop_length=acfg["hop_length"],
    )
    peak = np.max(np.abs(audio))
    if peak > 1e-8:
        audio /= peak
    return audio.astype(np.float32)


def encode_waveform(model, signal: np.ndarray, cfg: dict, time_frames: int, device: str) -> torch.Tensor:
    """Waveform → VAE latent mu (deterministic at eval). Returns (1, latent_dim)."""
    x = waveform_to_mel_tensor(signal, cfg, time_frames).to(device)
    with torch.no_grad():
        mu, _ = model.encode(x)
    return mu


def get_target_z_mean(
    model,
    target_atom_files: list,
    cfg: dict,
    time_frames: int,
    device: str,
) -> torch.Tensor:
    """Encode each target dictionary atom waveform and return mean z. (1, latent_dim)"""
    zs = []
    for f in target_atom_files:
        signal = np.load(f).astype(np.float32)
        z = encode_waveform(model, signal, cfg, time_frames, device)
        zs.append(z.cpu())
    return torch.mean(torch.cat(zs, dim=0), dim=0, keepdim=True)


def maple_apply_target_dict(
    signal: np.ndarray,
    target_dict: np.ndarray,
    n_atoms: int,
) -> np.ndarray:
    """
    Project signal onto target dictionary via matching pursuit,
    reconstruct using target atoms. This is the final timbral transfer step.
    """
    coefs, indices, positions, residual = matching_pursuit(signal.astype(np.float64), target_dict, n_atoms=n_atoms)
    atom_len = target_dict.shape[1]

    recon = np.zeros(len(signal), dtype=np.float64)
    for coef, idx, pos in zip(coefs, indices, positions):
        recon[pos : pos + atom_len] += coef * target_dict[idx]
    recon += 0.1 * residual

    peak = np.max(np.abs(recon))
    if peak > 1e-8:
        recon /= peak
    return recon.astype(np.float32)


def generate_hybrid(
    model: AudioVAE,
    source_path: str,
    target_atom_files: list,
    cfg: dict,
    output_dir: Path,
    steps: int = 10,
    mode: str = "slerp",
    device: str = "cpu",
):
    acfg = cfg["audio"]
    maple_cfg = cfg["maple"]
    sr = acfg["sample_rate"]
    time_frames = int(acfg["target_length_sec"] * sr / acfg["hop_length"]) + 1
    atom_len = int(acfg["dict_atom_length_sec"] * sr)
    n_atoms = maple_cfg["n_atoms"]
    source_name = Path(source_path).stem

    # Step 1: MAPLE self-reconstruction of source
    print("  [1/5] MAPLE self-reconstruction of source...")
    source = np.load(source_path).astype(np.float64)
    maple_recon = maple_self_reconstruct(source, atom_len, n_atoms)

    # Step 2: Encode MAPLE reconstruction → z_source
    print("  [2/5] VAE encode source...")
    z_source = encode_waveform(model, maple_recon, cfg, time_frames, device)

    # Step 3: Encode target dictionary atoms → z_target_mean
    print(f"  [3/5] VAE encode {len(target_atom_files)} target atoms → mean z...")
    z_target = get_target_z_mean(model, [str(f) for f in target_atom_files], cfg, time_frames, device)
    z_source = z_source.to(device)
    z_target = z_target.to(device)

    # Step 4: Interpolate z_source → z_target
    print(f"  [4/5] Interpolating ({mode}, {steps} steps)...")
    if mode == "slerp":
        z_interp = slerp(z_source, z_target, steps=steps)
    else:
        z_interp = linear_interpolate(z_source, z_target, steps=steps)

    # Step 5–6: Decode each z → mel → Griffin-Lim → apply target dict
    print("  [5/5] Decode + target MAPLE reconstruction...")
    target_dict, _ = build_dictionary([str(f) for f in target_atom_files])
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, z in enumerate(z_interp):
        z = z.unsqueeze(0).to(device)
        with torch.no_grad():
            mel_recon = model.decode(z, output_size=(acfg["n_mels"], time_frames))
        mel_np = mel_recon.squeeze().cpu().numpy()

        decoded_waveform = mel_tensor_to_audio(mel_np, cfg)
        hybrid = maple_apply_target_dict(decoded_waveform, target_dict, n_atoms)

        alpha = i / (steps - 1) if steps > 1 else 0.0
        out_path = output_dir / f"{source_name}_{mode}_step{i:02d}_a{alpha:.2f}.wav"
        sf.write(str(out_path), hybrid, sr)

    print(f"  Saved {steps} files → {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best.pt")
    parser.add_argument("--source", required=True, help="Path to source .npy waveform segment")
    parser.add_argument("--target-category", required=True, help="Target sound category name")
    parser.add_argument("--mode", default="slerp", choices=["slerp", "lerp"])
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model, _ = load_model(args.checkpoint, device)

    proc_dir = cfg["data"]["processed_dir"]
    target_atom_dir = Path(proc_dir) / "segmented" / "dictionaries" / args.target_category
    target_files = sorted(target_atom_dir.rglob("*.npy"))
    if not target_files:
        raise FileNotFoundError(
            f"No atom files for '{args.target_category}' in {target_atom_dir}. "
            "Run preprocessing first."
        )

    output_dir = Path(cfg["generation"]["output_dir"]) / args.target_category

    print(f"\n=== Generating: {Path(args.source).stem} → {args.target_category} ===")
    generate_hybrid(
        model=model,
        source_path=args.source,
        target_atom_files=target_files,
        cfg=cfg,
        output_dir=output_dir,
        steps=args.steps,
        mode=args.mode,
        device=device,
    )


if __name__ == "__main__":
    main()
