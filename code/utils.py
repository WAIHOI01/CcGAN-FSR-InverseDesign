"""Shared utilities for CcGAN-FSR inverse design pipeline.

Consolidates helpers previously spread across:
  inverse_tandem_compare_common.py, inverse_tandem_compare_common_v2.py,
  inverse_tandem_compare_common_v3.py
"""

import os
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from models import (
    CURVE_DIM,
    FREQ_GRID,
    NUM_FREQ,
    PARAM_KEYS,
    build_forward_model,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PYCODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(PYCODE_DIR, ".."))
# The paper's filtered v3 model uses the 7,837-sample corpus. The submission
# package stores it under dataset/filtered; the working repository keeps the
# same samples in FSR_dataset_0326. dataset/full (14,967) is retained for the
# earlier full-corpus comparison but is no longer the default.
DATASET_FILTERED = os.path.join(PROJECT_ROOT, "dataset", "filtered")
DEFAULT_DATA_DIR = DATASET_FILTERED if os.path.isdir(DATASET_FILTERED) else os.path.join(PROJECT_ROOT, "FSR_dataset_0326")


# ---------------------------------------------------------------------------
# Device / seed / directories
# ---------------------------------------------------------------------------
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed=42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs(save_dir):
    os.makedirs(os.path.join(save_dir, "img"), exist_ok=True)
    os.makedirs(os.path.join(save_dir, "model"), exist_ok=True)
    os.makedirs(os.path.join(save_dir, "csv"), exist_ok=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_dataset(data_dir=None):
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR
    s11 = np.load(os.path.join(data_dir, "FSR_S11_all.npy")).astype(np.float32)
    s21 = np.load(os.path.join(data_dir, "FSR_S21_all.npy")).astype(np.float32)
    ar = np.load(os.path.join(data_dir, "FSR_AR_all.npy")).astype(np.float32)
    params = np.load(os.path.join(data_dir, "FSR_param_all.npy"), allow_pickle=False)

    if params.dtype.names is not None:
        param_all = np.column_stack([params[k] for k in PARAM_KEYS]).astype(np.float32)
    else:
        param_all = params.astype(np.float32)

    curve_all = np.concatenate((s11, s21, ar), axis=1).astype(np.float32)
    return {"s11": s11, "s21": s21, "ar": ar, "param_all": param_all, "curve_all": curve_all}


def get_inverse_curve_input(dataset, input_mode):
    if input_mode == "s21_ar":
        curve_input = np.concatenate((dataset["s21"], dataset["ar"]), axis=1).astype(np.float32)
        description = "S21 + AR"
    elif input_mode == "all":
        curve_input = dataset["curve_all"]
        description = "S11 + S21 + AR"
    else:
        raise ValueError(f"Unsupported input_mode: {input_mode}")
    return curve_input, description


# ---------------------------------------------------------------------------
# Train/val split
# ---------------------------------------------------------------------------
def get_split_indices(num_samples, train_ratio=0.85, seed=42):
    generator = torch.Generator()
    generator.manual_seed(seed)
    indices = torch.randperm(num_samples, generator=generator)
    train_size = int(train_ratio * num_samples)
    return indices[:train_size].cpu().numpy(), indices[train_size:].cpu().numpy()


# ---------------------------------------------------------------------------
# Scaler
# ---------------------------------------------------------------------------
def fit_and_save_scaler(param_all, train_indices, scaler_path):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(param_all[train_indices])
    joblib.dump(scaler, scaler_path)
    return scaler, scaler.transform(param_all).astype(np.float32)


# ---------------------------------------------------------------------------
# Index persistence
# ---------------------------------------------------------------------------
def save_indices(save_dir, suffix, train_indices, val_indices):
    pd.DataFrame({"sample_index": train_indices}).to_csv(
        os.path.join(save_dir, "csv", f"train_indices_{suffix}.csv"), index=False
    )
    pd.DataFrame({"sample_index": val_indices}).to_csv(
        os.path.join(save_dir, "csv", f"val_indices_{suffix}.csv"), index=False
    )


# ---------------------------------------------------------------------------
# Evaluation tables
# ---------------------------------------------------------------------------
def build_eval_table(sample_indices, gt_phys, pred_phys):
    rows = []
    for sample_index, gt_row, pred_row in zip(sample_indices, gt_phys, pred_phys):
        row = {"sample_index": int(sample_index)}
        for key, value in zip(PARAM_KEYS, gt_row):
            row[f"gt_{key}"] = float(value)
        for key, value in zip(PARAM_KEYS, pred_row):
            row[f"pred_{key}"] = float(value)
        for key, gt_value, pred_value in zip(PARAM_KEYS, gt_row, pred_row):
            row[f"abs_err_{key}"] = float(abs(pred_value - gt_value))
        row["mean_abs_err"] = float(np.mean(np.abs(pred_row - gt_row)))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def append_time_log(save_dir, lines):
    with open(os.path.join(save_dir, "time.txt"), "a", encoding="utf-8") as f:
        f.writelines(lines)
        f.writelines("------------------- end -------------------\n")


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def plot_reconstruction(freq, target_curve, pred_curve, save_path, title):
    target_s11 = target_curve[:NUM_FREQ]
    target_s21 = target_curve[NUM_FREQ:2 * NUM_FREQ]
    target_ar = target_curve[2 * NUM_FREQ:]
    pred_s11 = pred_curve[:NUM_FREQ]
    pred_s21 = pred_curve[NUM_FREQ:2 * NUM_FREQ]
    pred_ar = pred_curve[2 * NUM_FREQ:]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, t_s, p_s, name in zip(
        axes,
        [target_s11, target_s21, target_ar],
        [pred_s11, pred_s21, pred_ar],
        ["S11", "S21", "AR"],
    ):
        ax.plot(freq, t_s, label=f"Target {name}")
        ax.plot(freq, p_s, "--", label=f"Recon {name}")
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.legend()
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def moving_average(y, window):
    y = np.asarray(y, dtype=np.float64)
    if len(y) == 0:
        return y
    window = max(1, int(window))
    if window == 1:
        return y.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def apply_ieee_loss_style():
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 8,
        "mathtext.fontset": "stix",
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.8,
    })


def plot_raw_and_smooth(ax, x, y, color, label, linestyle="-", smooth_window=61):
    x = np.asarray(x)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y) & (y > 0)
    if not np.any(valid):
        return
    xv = x[valid]
    yv = y[valid]
    ax.plot(xv, yv, color=color, linestyle=linestyle, linewidth=0.7, alpha=0.20, zorder=1)
    ax.plot(
        xv, moving_average(yv, smooth_window),
        color=color, linestyle=linestyle, linewidth=1.6, alpha=1.0,
        label=label, zorder=10,
    )


def decorate_stage_axis(ax, split_epoch, total_epochs):
    ax.axvline(split_epoch, color="gray", linestyle="--", linewidth=0.9, alpha=0.9)
    bbox_style = {"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5}
    ax.text(0.27, 0.68, "Stage 1\nInverse Pre-training", transform=ax.transAxes,
            ha="center", va="center", fontsize=6.5, linespacing=1.0, bbox=bbox_style, zorder=20)
    ax.text(0.69, 0.68, "Stage 2\nTandem Fine-tuning", transform=ax.transAxes,
            ha="center", va="center", fontsize=6.5, linespacing=1.0, bbox=bbox_style, zorder=20)
    ax.set_xlim(0, total_epochs)
    ax.set_xticks([0, 1000, 2000, 3000, 4000, total_epochs])
    ax.tick_params(direction="in", which="both")
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.25)


def save_single_column_figure(fig, png_path):
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    pdf_path = os.path.splitext(png_path)[0] + ".pdf"
    fig.savefig(pdf_path, bbox_inches="tight")


def style_legend_with_backdrop(legend):
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_alpha(0.88)
    frame.set_edgecolor("none")


# ---------------------------------------------------------------------------
# Forward curve prediction from physical params
# ---------------------------------------------------------------------------
def predict_curves_from_phys_params(param_phys, suffix, forward_arch="resnetmlp", batch_size=256):
    param_phys = np.asarray(param_phys, dtype=np.float32)
    if len(param_phys) == 0:
        return np.zeros((0, CURVE_DIM), dtype=np.float32)

    forward_dir = os.path.join(PROJECT_ROOT, f"{suffix}_forward_{forward_arch}_FSR")
    scaler_path = os.path.join(forward_dir, "model", f"param_scaler_{suffix}.pkl")
    forward_path = os.path.join(forward_dir, "model", f"forward_{forward_arch}_best_{suffix}.pth")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Missing scaler: {scaler_path}")
    if not os.path.exists(forward_path):
        raise FileNotFoundError(f"Missing forward model: {forward_path}")

    scaler = joblib.load(scaler_path)
    if not isinstance(scaler, MinMaxScaler):
        raise TypeError("Loaded scaler is not a MinMaxScaler")

    params_scaled = scaler.transform(param_phys).astype(np.float32)
    device = get_device()
    model = build_forward_model(forward_arch).to(device)
    model.load_state_dict(torch.load(forward_path, map_location=device, weights_only=True))
    model.eval()

    curve_preds = []
    with torch.no_grad():
        for start in range(0, len(params_scaled), batch_size):
            batch = torch.tensor(params_scaled[start:start + batch_size], dtype=torch.float32, device=device)
            curve_preds.append(model(batch).cpu().numpy())
    return np.concatenate(curve_preds, axis=0)


# ---------------------------------------------------------------------------
# Curve metrics
# ---------------------------------------------------------------------------
def build_curve_metric_df(target_curves, pred_curves, prefix):
    abs_diff = np.abs(pred_curves - target_curves)
    sq_diff = (pred_curves - target_curves) ** 2
    return pd.DataFrame({
        f"{prefix}_curve_mae": abs_diff.mean(axis=1),
        f"{prefix}_curve_mse": sq_diff.mean(axis=1),
        f"{prefix}_s11_mae": abs_diff[:, :NUM_FREQ].mean(axis=1),
        f"{prefix}_s21_mae": abs_diff[:, NUM_FREQ:2 * NUM_FREQ].mean(axis=1),
        f"{prefix}_ar_mae": abs_diff[:, 2 * NUM_FREQ:].mean(axis=1),
    })


def build_cst_param_triplets(top_cases):
    rows = []
    for _, case in top_cases.iterrows():
        shared = {
            "sample_index": int(case["sample_index"]),
            "curve_mae_improvement": float(case["curve_mae_improvement"]),
            "s21_mae_improvement": float(case["s21_mae_improvement"]),
            "ar_mae_improvement": float(case["ar_mae_improvement"]),
            "param_mae_gap": float(case["param_mae_gap"]),
            "inverse_curve_mae": float(case["inverse_curve_mae"]),
            "tandem_curve_mae": float(case["tandem_curve_mae"]),
            "overall_inverse_mae": float(case["overall_inverse_mae"]),
            "overall_tandem_mae": float(case["overall_tandem_mae"]),
            "selected_gap_score": float(case["selected_gap_score"]),
        }
        for source, prefix in (("ground_truth", "gt"), ("inverse", "pred_inverse"), ("tandem", "pred_tandem")):
            row = dict(shared)
            row["source"] = source
            for key in PARAM_KEYS:
                if source == "ground_truth":
                    row[key] = float(case[f"gt_{key}_inverse"])
                elif source == "inverse":
                    row[key] = float(case[f"pred_{key}_inverse"])
                else:
                    row[key] = float(case[f"pred_{key}_tandem"])
            rows.append(row)
    return pd.DataFrame(rows)
