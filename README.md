# CcGAN-FSR-InverseDesign

Open-source code for the paper:

> **"Out-of-Distribution Generalization in Generative Inverse Design of Frequency Selective Rasorbers"**

## Environment

| Dependency | Version |
|---|---|
| Python | 3.10.15 |
| PyTorch | 2.5.1 |
| NumPy | ≥1.24 |
| Pandas | ≥2.0 |
| scikit-learn | ≥1.3 |
| Matplotlib | ≥3.7 |
| joblib | ≥1.3 |

Install dependencies:
```bash
pip install torch==2.5.1 numpy pandas scikit-learn matplotlib joblib
```

## Project Structure

```
├── run_pipeline.sh          # Full inverse-design tandem pipeline
├── run_sweep.sh             # CcGAN sweep (cGAN + CcGAN hard/soft)
├── dataset/                 # Unified dataset directory
│   ├── FSR_S11_all.npy      # S11 curves (N × 141)
│   ├── FSR_S21_all.npy      # S21 curves (N × 141)
│   ├── FSR_AR_all.npy       # AR curves (N × 141)
│   ├── FSR_label_all.npy    # Passband/absorption band labels (N × 4)
│   └── FSR_label_extra.npy  # Additional metadata
├── code/
│   ├── models.py            # All model architectures (forward, inverse, tandem)
│   ├── utils.py             # Shared utilities (data loading, scaler, evaluation)
│   ├── training.py          # Training functions (forward, inverse, tandem)
│   ├── analysis.py          # Post-training analysis (loss plots, case selection)
│   ├── preprocess.py        # Data preprocessing (merge FSR dataset splits)
│   │
│   ├── train_forward.py     # [entry] Forward model training
│   ├── train_inverse.py     # [entry] Inverse model training
│   ├── train_tandem.py      # [entry] Tandem fine-tuning
│   ├── plot_loss.py         # [entry] Loss comparison plotting
│   ├── select_cases.py      # [entry] Parameter-gap case selection
│   │
│   ├── train_cgan.py        # [entry] Baseline cGAN for S-parameter generation
│   ├── train_ccgan.py       # [entry] CcGAN with vicinal label smoothing
│   ├── train_cddpm.py       # [entry] cDDPM baseline (1D U-Net + DDPM)
│   ├── test_fid_speed.py    # [entry] FID & inference speed benchmark
│   └── plot_heatmap.py      # [entry] Recovery band heatmap generation
├── model/                   # Trained model outputs
│   ├── cGAN_baseline/       # cGAN checkpoints
│   ├── CcGAN_hard/          # CcGAN hard checkpoints
│   ├── CcGAN_soft/          # CcGAN soft checkpoints
│   └── cDDPM_baseline/      # cDDPM checkpoints
└── figs_paper_recovery_heatmap/  # Heatmap outputs (CSV + PDF/PNG)
```

## Pipeline Overview

### 1. Inverse-Design Tandem Pipeline (`run_pipeline.sh`)

The main pipeline for the paper's inverse design approach. It trains a **two-stage tandem model** where an inverse network predicts design parameters from S-parameter curves, and a frozen forward model provides physics-constrained feedback.

**Stage 1 — Inverse Pre-training:**
- Input: S11/S21/AR curves (3 × 141 frequency points)
- Output: 7 design parameters (d, diff_r, gap_sq, r_sq, r_sq_sm, t_sublayer, w_sq_sm)
- Loss: parameter MSE + phantom curve MSE (via frozen forward model)

**Stage 2 — Tandem Fine-tuning:**
- The inverse model is fine-tuned end-to-end with a frozen forward model
- Loss: curve reconstruction MSE + λ · weighted param MSE
- λ decays from λ_init → λ_final via cosine schedule
- Sensitivity weighting: Jacobian-based parameter importance for the param loss term

**Architectures:**
| Model | Architecture | Input | Output |
|---|---|---|---|
| Forward | ResNetMLP (4 residual blocks, 512 hidden) | 7 params (scaled) | 423-d curve (S11+S21+AR) |
| Inverse | Multi-Branch ResNet (3 branches + 4 residual blocks) | 423-d curve | 7 params (scaled) |

**Individual steps:**
```bash
# Data preprocessing
python code/preprocess.py

# Forward model (param -> curve)
python code/train_forward.py --arch resnetmlp --physics_weight 0.01 --epochs 5000

# Inverse model (curve -> param, with phantom curve loss)
python code/train_inverse.py --input_mode all --forward_arch resnetmlp --inverse_arch multibranch_resnet --epochs 5000

# Tandem fine-tuning
python code/train_tandem.py --input_mode all --forward_arch resnetmlp --inverse_arch multibranch_resnet \
    --total_epochs 5000 --tandem_epochs 2500 --inverse_init_epoch 2500 \
    --lambda_init 0.5 --lambda_final 0.5 --use_sensitivity_weighting

# Loss plotting
python code/plot_loss.py --forward_arch resnetmlp --inverse_arch multibranch_resnet

# Case selection (parameter-gap analysis)
python code/select_cases.py --forward_arch resnetmlp --inverse_arch multibranch_resnet \
    --top_params 3 --top_k 8
```

### 2. CcGAN Sweep (`run_sweep.sh`)

Trains generative models for S-parameter curve generation:
- **cGAN** — baseline conditional GAN with ConvTranspose1d generator
- **CcGAN (hard)** — CcGAN with hard vicinal label filtering (κ = 1.4)
- **CcGAN (soft)** — CcGAN with soft kernel-density-based label weighting (κ = 0.62)

```bash
python code/train_cgan.py --epochs 30000
python code/train_ccgan.py --epochs 30000 --threshold_type hard --kappa=-1.4
python code/train_ccgan.py --epochs 30000 --threshold_type soft --kappa=-0.62
```

### 3. cDDPM Baseline (`train_cddpm.py`)

Trains a native conditional DDPM (Denoising Diffusion Probabilistic Model) as an additional generative baseline for comparison with CcGAN. Uses a 1D U-Net with sinusoidal time embeddings and label-conditioned denoising.

- **Architecture**: 1D U-Net with residual blocks, GroupNorm, and time/label embeddings
- **Diffusion**: Standard DDPM with T=200 timesteps, linear beta schedule
- **Input**: 5-channel (S11+S21+AR + 2 smooth band masks), conditioned on 4 label indices
- **Output**: 3-channel denoised curves (S11, S21, AR) scaled to [-1, 1]

```bash
python code/train_cddpm.py --epochs 2000 --batch_size 128 --lr 2e-4 --base_ch 64
```

### 4. FID & Speed Benchmark (`test_fid_speed.py`)

Benchmarks generative model quality (FID) and inference speed across all four models:
cGAN, CcGAN (hard), CcGAN (soft), and cDDPM.

- **FID**: Fréchet Inception Distance between real and generated S21+AR feature distributions
- **Speed**: Single-sample and batch-500 inference time (ms)
- **DDIM sampling**: cDDPM uses 20-step DDIM accelerated sampling

```bash
python code/test_fid_speed.py
```

### 5. Recovery Band Heatmap (`plot_heatmap.py`)

Generates publication-quality heatmaps showing recovery performance across the
(passband center, absorption center) frequency grid for all generative models.

- **Input**: Trained model checkpoints + `dataset/FSR_label_all.npy` (for density map)
- **Method**: Grid scan over 141×141 frequency pairs with dynamic bandwidth sampling
- **Output**: 4–5 standalone PDF/PNG heatmaps + `heatmap_recovery_data.csv`
- **Cache**: Saves `grid_scan_cache.npz` for fast replotting with `--skip_scan`
- **Runtime**: ~1.5 hours for full grid scan with default settings (5 bandwidth samples)

```bash
# Full scan (takes ~1.5 hours):
python code/plot_heatmap.py \
    --cgan_path ../model/cGAN_baseline/model/Generator_epoch30000.pth \
    --ccgan_hard_path ../model/CcGAN_hard/model/Generator_epoch30000.pth \
    --ccgan_soft_path ../model/CcGAN_soft/model/Generator_epoch30000.pth \
    --cddpm_path ../model/cDDPM_baseline/model/final.pth \
    --out_dir ../figs_paper_recovery_heatmap

# Fast replotting from cache:
python code/plot_heatmap.py \
    --cgan_path ../model/cGAN_baseline/model/Generator_epoch30000.pth \
    --ccgan_hard_path ../model/CcGAN_hard/model/Generator_epoch30000.pth \
    --ccgan_soft_path ../model/CcGAN_soft/model/Generator_epoch30000.pth \
    --cddpm_path ../model/cDDPM_baseline/model/final.pth \
    --out_dir ../figs_paper_recovery_heatmap --skip_scan
```

## Data Format

The unified dataset (`dataset/`) contains:
- `FSR_S11_all.npy` — S11 curves (N × 141)
- `FSR_S21_all.npy` — S21 curves (N × 141)
- `FSR_AR_all.npy` — AR curves (N × 141)
- `FSR_label_all.npy` — Passband/absorption band labels (N × 4)
- `FSR_label_extra.npy` — Additional metadata

Frequency grid: 2.0–16.0 GHz, 141 points (0.1 GHz spacing).

Design parameters (code → paper notation):
| Code Key | Paper Symbol | Physical Description |
|---|---|---|
| `d` | *d* | Substrate thickness |
| `diff_r` | *d*<sub>r1</sub> | Difference r − r_sq_sm (resistive layer spacing) |
| `gap_sq` | *gap* | Square gap size between elements |
| `r_sq` | *r*<sub>s</sub> | Sheet resistance of square patch |
| `r_sq_sm` | *r*<sub>q</sub> | Equivalent resistance (Smith chart derived) |
| `t_sublayer` | *h*<sub>2</sub> | Sublayer (dielectric) thickness |
| `w_sq_sm` | *w*<sub>q</sub> | Square patch width |

## Output Directories

After running the pipeline, the following output directories are created under the project root:

```
model/
├── cGAN_baseline/          # cGAN checkpoints (model/) + logs + images
├── CcGAN_hard/             # CcGAN hard checkpoints (model/) + logs + images
├── CcGAN_soft/             # CcGAN soft checkpoints (model/) + logs + images
└── cDDPM_baseline/         # cDDPM checkpoints (model/) + logs + images

v3_forward_resnetmlp_FSR/           # Forward model outputs
v3_inverse_multibranch_resnet_FSR/  # Inverse model outputs
v3_tandem_inverse_multibranch_resnet_resnetmlp_FSR/  # Tandem model outputs
v3_compare_inverse_tandem_multibranch_resnet_resnetmlp_FSR/  # Comparison outputs

figs_paper_recovery_heatmap/        # Heatmap figures (PDF/PNG) + grid_scan_cache.npz + CSV
```

Each contains `model/`, `csv/`, `img/` subdirectories with checkpoints, metrics, and figures.

## Key Design Choices

1. **Phantom curve loss** — The inverse model uses a frozen forward model to compute a curve-space reconstruction loss during training, providing physics-constrained supervision beyond direct parameter regression.

2. **Sensitivity-weighted tandem loss** — Jacobian-based parameter sensitivity weights prioritize parameters that most affect the S-parameter curves, improving inverse prediction accuracy for geometrically sensitive parameters.

3. **Cosine λ schedule** — The trade-off between curve reconstruction and parameter accuracy decays smoothly during tandem training, allowing the model to first focus on curve matching then refine parameter predictions.

4. **Multi-branch inverse architecture** — Separate S11/S21/AR branches with residual fusion blocks enable the inverse model to learn component-specific features before combining them for parameter prediction.

## Citation

If you use this code, please cite the corresponding paper:

```
@article{...,
  title={Out-of-Distribution Generalization in Generative Inverse Design of Frequency Selective Rasorbers},
  author={...},
  journal={...},
  year={...}
}
```
