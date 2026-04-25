# Sound Hybridization

Take a source sound (e.g. jazz, orchestra, birds) and reconstruct it using instrument atoms from a dictionary — producing audio that keeps the original's structure but sounds like it's made of different instruments.

## How it works

1. **MAPLE** — decomposes the source into a sparse set of instrument atoms
2. **VAE** — learns a latent space of sound structure, enabling interpolation between source and target
3. **Generation** — decodes interpolated latent vectors back to audio

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
# Preprocess
python3 src/preprocessing/normalize.py
python3 src/preprocessing/segment.py
python3 src/preprocessing/maple_features.py

# Train
python3 src/vae/train.py --config configs/config.yaml

# Generate
python3 src/generation/generate.py \
    --checkpoint outputs/checkpoints/best.pt \
    --source data/processed/segmented/source/orchestra/target_orchestra_seg0000.npy \
    --target-category instruments
```
