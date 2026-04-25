# Sound Hybridization Project — Claude Code Context

## What This Project Does
Deep learning pipeline that hybridizes audio: given a raw source sound (e.g. violin) and a
target sound dictionary (e.g. bird calls), produce audio that keeps the musical/temporal
structure of the source but adopts the timbre of the target.

**Sequential pipeline (single track):**
```
Raw audio
  → MAPLE self-reconstruction  (source structure captured as sparse atoms)
  → log-Mel spectrogram of reconstruction
  → VAE encoder → latent z
  → interpolate z toward target category mean z
  → VAE decoder → log-Mel
  → Griffin-Lim → waveform
  → MAPLE with target dictionary  (timbral transfer)
  → Hybrid audio
```

The creative mode (no target sound) replaces the interpolation step with latent
space sampling or perturbation, producing novel sounds not tied to any target category.

## Project Structure
```
sound-hybridization/
├── CLAUDE.md                  ← you are here
├── configs/
│   └── config.yaml            ← all hyperparameters, paths, sample rates
├── data/
│   ├── raw/                   ← original unprocessed audio files (.wav, .mp3)
│   ├── dictionaries/          ← target sound dictionaries (organized by category)
│   │   ├── birds/
│   │   ├── instruments/
│   │   └── environmental/
│   └── processed/             ← normalized, segmented, padded clips
├── src/
│   ├── preprocessing/
│   │   ├── normalize.py       ← resample to mono 22050Hz, normalize amplitude
│   │   ├── segment.py         ← slice into fixed-length chunks (pad if short)
│   │   ├── features.py        ← Mel-spectrogram, MFCC extraction (raw audio)
│   │   └── maple_features.py  ← MAPLE self-recon + mel extraction (VAE training data)
│   ├── sound_model/
│   │   ├── maple.py           ← MAPLE matching pursuit core implementation
│   │   └── hybrid_mp.py       ← MAPLE diagnostic: decomp stats for a source+dict pair
│   ├── vae/
│   │   ├── model.py           ← VAE architecture (encoder + decoder)
│   │   ├── train.py           ← training loop with reconstruction + KL loss
│   │   └── latent_ops.py      ← interpolation, arithmetic in latent space
│   ├── generation/
│   │   └── generate.py        ← apply sound model to latent z, decode to audio
│   └── evaluation/
│       ├── metrics.py         ← spectral loss, CLAP similarity, MFCDs
│       └── listening_test.py  ← generate comparison audio sets for human eval
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_maple_experiments.ipynb
│   ├── 03_vae_training.ipynb
│   └── 04_hybridization_eval.ipynb
├── outputs/
│   ├── hybrid/                ← generated hybrid audio files
│   └── checkpoints/           ← saved model weights
└── tests/
    ├── test_preprocessing.py
    ├── test_maple.py
    └── test_vae.py
```

## Key Design Decisions (do not change without discussion)
- **Sample rate**: 22050 Hz mono (configurable in config.yaml)
- **Segment length**: 2 seconds (44100 samples) — pad shorter clips with silence
- **Dictionary clips**: 0.5s atoms — shorter than target, as in the literature
- **VAE input**: Mel-spectrogram (128 bins, hop 512) flattened or used as 2D input
- **Latent dim**: 128 (start here, tune later)
- **Reconstruction check FIRST**: before any hybridization, verify VAE can reconstruct input (MSE < threshold)

## Phase Priorities (build in this order)
1. Preprocessing pipeline — get clean, normalized, segmented data
2. MAPLE on a single dictionary pair — establish baseline hybrid
3. VAE that reconstructs cleanly — verify convergence before latent manipulation
4. Latent space hybridization — interpolate between source and target z
5. Evaluation — CLAP similarity scores, spectral loss, listening sets

## Audio Augmentation (for expanding small dictionaries)
Use AudioStretchy (PyPI) for time-stretching without pitch change.
For pitch+time: use SoX via subprocess or python-stretch.
Ratios: 0.75x, 1.0x, 1.25x, 1.5x — gives 4x data from each clip.

## Evaluation Strategy
- **Objective**: CLAP embedding cosine similarity (source preservation + target adoption)
- **Objective**: Mel-spectrogram L1 loss (reconstruction fidelity)
- **Perceptual**: Generate A/B/C sets (source, target, hybrid) for listening tests
- **Novelty metric**: CLAP similarity to *neither* source nor target — low on both = genuinely novel sound

## Dependencies
See requirements.txt. Key packages:
- librosa, soundfile — audio I/O and features
- torch, torchaudio — VAE and deep learning
- numpy, scipy — signal processing
- audiostretchy — time-stretching augmentation
- laion-clap — CLAP embeddings for evaluation (optional, heavy)
- matplotlib — visualization

## Common Pitfalls to Avoid
- VAE on raw waveforms is hard — use Mel-spectrograms as input
- Dictionaries must be same-length atoms (pad/trim aggressively)
- MAPLE can be slow — cache decompositions to disk
- KL weight annealing helps VAE convergence (start beta=0, ramp to 1)
- Always check for NaN losses in early VAE training

## Running the Pipeline
```bash
# 1. Install deps
pip install -r requirements.txt

# 2. Put audio in data/raw/ and data/dictionaries/{category}/

# 3. Preprocess: normalize → segment → MAPLE recon → mel-specs
python src/preprocessing/normalize.py
python src/preprocessing/segment.py
python src/preprocessing/maple_features.py   # slow — run once, results cached to disk

# 4. (Optional) MAPLE diagnostic — inspect atom coverage before training
python src/sound_model/hybrid_mp.py \
    --source data/processed/segmented/source/violin_seg0000.npy \
    --target-category birds

# 5. Train VAE on MAPLE-reconstruction mel-specs
python src/vae/train.py --config configs/config.yaml

# 6. Generate hybrids (sequential pipeline)
python src/generation/generate.py \
    --checkpoint outputs/checkpoints/best.pt \
    --source data/processed/segmented/source/violin_seg0000.npy \
    --target-category birds \
    --mode slerp --steps 10

# 7. Evaluate
python src/evaluation/metrics.py
```
