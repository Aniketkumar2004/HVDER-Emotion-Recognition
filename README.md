# HVDER — Paper Reproduction Code

**VAE-Integrated Multiscale Generative Diffusion Modeling for Incomplete Multimodal Emotion Recognition**

This codebase reproduces Tables I, II, III, IV, and V from the paper.

---

## Project Structure

```
hvder/
├── data/
│   └── dataset.py          ← 
├── models/
│   └── hvder.py            ← Full HVDER model (VAE + Diffusion + Fusion)
├── utils/
│   ├── trainer.py          ← Training loop, evaluation, benchmarks
│   └── reporting.py        ← Table printing, CSV export
├── run_experiments.py      ← Main runner (all experiments)
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install torch numpy scikit-learn tqdm pandas matplotlib

# 2. Fast sanity check (5 epochs, small model)
python run_experiments.py --quick --mode random

# 3. Full fixed-missing benchmark (Table I/II)
python run_experiments.py --mode fixed --dataset mosei --epochs 80

# 4. Full random-missing benchmark (Table III/IV)
python run_experiments.py --mode random --dataset mosei --epochs 80

# 5. Ablation study (Table V)
python run_experiments.py --mode ablation --dataset mosi --epochs 40

# 6. Run everything on both datasets
python run_experiments.py --mode all --dataset both --epochs 80
```

---

## Using Real CMU-MOSEI / CMU-MOSI Data

The real datasets require a licence. Once you have the data, extract features
using the CMU-MultimodalSDK and save them as:

```
data/real/mosei/
    text_train.npy    shape (16326, 300)
    text_val.npy      shape (1871, 300)
    text_test.npy     shape (4659, 300)
    visual_train.npy  shape (16326, 35)
    visual_val.npy    shape (1871, 35)
    visual_test.npy   shape (4659, 35)
    audio_train.npy   shape (16326, 74)
    audio_val.npy     shape (1871, 74)
    audio_test.npy    shape (4659, 74)
    labels_train.npy  shape (16326,)   float32, 0 or 1
    labels_val.npy    shape (1871,)
    labels_test.npy   shape (4659,)
```

Then run:
```bash
python run_experiments.py --data_dir data/real/mosei --dataset mosei --epochs 80
```

---

## Paper Hyperparameters (all implemented exactly)

| Hyperparameter     | Value  | Location in paper   |
|--------------------|--------|---------------------|
| latent_dim (d)     | 64     | Section IV-D        |
| Diffusion steps T  | 100    | Section IV-D        |
| β_min              | 1e-4   | Eq. 3               |
| β_max              | 2e-2   | Eq. 3               |
| λ_KL               | 0.5    | Section III-G       |
| α (diffusion)      | 0.1    | Section III-G       |
| β (classification) | 0.1    | Section III-G       |
| γ (alignment)      | 0.1    | Section III-G       |
| Optimizer          | Adam   | Section IV-D        |
| Learning rate      | 1e-4   | Section IV-D        |
| Batch size         | 64     | Section IV-D        |
| Max epochs         | 80     | Section IV-D        |

---

## Paper Results vs. Your Results

### Table I — Fixed Missing (CMU-MOSEI)
| Combo  | Paper (ACC2/F1) |
|--------|-----------------|
| t      | 85.5 / 85.4     |
| v      | 63.5 / 62.0     |
| a      | 62.8 / 61.2     |
| t,v    | 85.5 / 85.2     |
| t,a    | 85.3 / 85.5     |
| v,a    | 64.9 / 58.2     |
| t,v,a  | 86.0 / 85.8     |
| **Avg**| **76.8 / 75.4** |

### Table III — Random Missing (CMU-MOSEI)
| MR  | Paper (ACC2/F1) |
|-----|-----------------|
| 0.0 | 86.1 / 85.8     |
| 0.1 | 84.2 / 83.8     |
| 0.2 | 82.4 / 81.5     |
| 0.3 | 81.6 / 80.5     |
| 0.4 | 79.4 / 78.1     |
| 0.5 | 77.0 / 75.4     |
| 0.6 | 76.0 / 74.2     |
| 0.7 | 75.4 / 72.5     |

---

## Why Results May Differ From Paper

1. **Synthetic data** — Real data has genuine cross-modal correlations;
   synthetic data is calibrated to be hard but is not identical.

2. **GPU vs CPU** — Paper used NVIDIA RTX 5070 Ti. CPU training has
   identical math but is slower, so you may train fewer effective epochs.

3. **T=100 steps** — Each full diffusion stage needs 100 denoising steps.
   On CPU, using T=20 or T=50 is more practical. Use `--epochs 80` for
   the closest comparison.

4. **Seed variation** — Paper reports averages over 5 seeds for random
   missing. The code defaults to 3 seeds for speed.

---

## Architecture Map (Code ↔ Paper)

| Paper equation/section | Code location                          |
|------------------------|----------------------------------------|
| Eq. 1 (VAE encoder)    | `models/hvder.py` → `ModalityVAE.encode()` |
| Eq. 2-4 (forward diff) | `models/hvder.py` → `DiffusionStage.q_sample()` |
| Eq. 5 (CondEnc)        | `models/hvder.py` → `ConditionEncoder.forward()` |
| Eq. 10 (coarse loss)   | `models/hvder.py` → `DiffusionStage.training_loss()` |
| Eq. 12 (fine loss)     | `models/hvder.py` → `DiffusionStage.training_loss()` w/ coarse_z |
| Eq. 13 (DDPM sampler)  | `models/hvder.py` → `DiffusionStage.ddpm_sample()` |
| Eq. 17 (align loss)    | `models/hvder.py` → `HVDER.forward()` → L_align |
| Eq. 18 (cross-attn)    | `models/hvder.py` → `CrossModalFusion.forward()` |
| Eq. 19 (total loss)    | `models/hvder.py` → `HVDER.forward()` → L_total |
| Eq. 21 (KL loss)       | `models/hvder.py` → `ModalityVAE.kl_loss()` |
| Eq. 22 (BCE cls)       | `models/hvder.py` → `HVDER.forward()` → L_cls |
| Eq. 23 (MR formula)    | `data/dataset.py` → `apply_missing_random()` |
| Table I/II setup       | `utils/trainer.py` → `run_fixed_missing_benchmark()` |
| Table III/IV setup     | `utils/trainer.py` → `run_random_missing_benchmark()` |
| Table V (ablation)     | `run_experiments.py` → `run_ablation_experiment()` |
