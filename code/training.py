"""Training functions for the CcGAN-FSR inverse design pipeline.

Consolidates forward/inverse/tandem training previously in:
  inverse_tandem_compare_common_v3.py, inverse_tandem_compare_common_v2.py
"""

import os
import time
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from models import (
    CURVE_DIM,
    FREQ_GRID,
    NUM_FREQ,
    PARAM_KEYS,
    TandemNet,
    build_forward_model,
    build_inverse_model,
    count_parameters,
    physics_loss,
)
from utils import (
    PROJECT_ROOT,
    append_time_log,
    build_eval_table,
    ensure_dirs,
    fit_and_save_scaler,
    get_device,
    get_inverse_curve_input,
    get_split_indices,
    load_dataset,
    plot_reconstruction,
    save_indices,
    seed_everything,
)


# ---------------------------------------------------------------------------
# Lambda schedule
# ---------------------------------------------------------------------------
def get_lambda_schedule(epoch, total_epochs, lambda_init=0.5, lambda_final=0.01, warmup_epochs=100):
    if total_epochs <= 1:
        return float(lambda_final)
    if warmup_epochs >= total_epochs:
        return float(lambda_init)
    if epoch < warmup_epochs:
        return float(lambda_init)
    progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
    return float(lambda_final + 0.5 * (lambda_init - lambda_final) * (1.0 + np.cos(np.pi * progress)))


# ---------------------------------------------------------------------------
# Weighted parameter loss
# ---------------------------------------------------------------------------
def weighted_param_loss(pred_params, target_params, weights):
    sq_diff = (pred_params - target_params) ** 2
    return (sq_diff * weights.view(1, -1)).mean()


# ---------------------------------------------------------------------------
# Forward model validation
# ---------------------------------------------------------------------------
def validate_forward_accuracy(forward_model, val_param, val_curve, device, save_dir, suffix):
    forward_model.eval()
    with torch.no_grad():
        pred_curves = forward_model(val_param.to(device)).cpu().numpy()

    target_curves = val_curve.cpu().numpy()
    abs_errors = np.abs(pred_curves - target_curves)
    stats = {
        "S11_MAE": float(abs_errors[:, :NUM_FREQ].mean()),
        "S21_MAE": float(abs_errors[:, NUM_FREQ:2 * NUM_FREQ].mean()),
        "AR_MAE": float(abs_errors[:, 2 * NUM_FREQ:].mean()),
        "Overall_MAE": float(abs_errors.mean()),
        "S11_Max": float(abs_errors[:, :NUM_FREQ].max()),
        "S21_Max": float(abs_errors[:, NUM_FREQ:2 * NUM_FREQ].max()),
        "AR_Max": float(abs_errors[:, 2 * NUM_FREQ:].max()),
    }
    pd.DataFrame([stats]).to_csv(
        os.path.join(save_dir, "csv", f"forward_accuracy_validation_{suffix}.csv"), index=False
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, name, start, end in (
        (axes[0], "S11", 0, NUM_FREQ),
        (axes[1], "S21", NUM_FREQ, 2 * NUM_FREQ),
        (axes[2], "AR", 2 * NUM_FREQ, 3 * NUM_FREQ),
    ):
        sample_errors = abs_errors[:, start:end].mean(axis=1)
        ax.hist(sample_errors, bins=50, alpha=0.75, edgecolor="black")
        ax.set_xlabel(f"{name} MAE per sample")
        ax.set_ylabel("Count")
        ax.set_title(f"{name} Error Distribution")
        ax.axvline(float(np.median(sample_errors)), color="red", linestyle="--",
                   label=f"Median={np.median(sample_errors):.4f}")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "img", f"forward_accuracy_validation_{suffix}.png"), dpi=300)
    plt.close()
    return stats


# ---------------------------------------------------------------------------
# Sensitivity weighting
# ---------------------------------------------------------------------------
def compute_param_sensitivity_weights(forward_model, param_samples_scaled, device, curve_stride=1):
    forward_model.eval()
    param_tensor = torch.tensor(param_samples_scaled, dtype=torch.float32, device=device)
    param_tensor.requires_grad_(True)

    pred_curves = forward_model(param_tensor)
    curve_indices = list(range(0, pred_curves.shape[1], max(int(curve_stride), 1)))
    sensitivities = []

    for idx, curve_idx in enumerate(curve_indices):
        retain_graph = idx < len(curve_indices) - 1
        grad = torch.autograd.grad(
            pred_curves[:, curve_idx].sum(), param_tensor,
            retain_graph=retain_graph, create_graph=False,
        )[0]
        sensitivities.append(grad.abs().mean(dim=0).detach().cpu())

    sensitivity_matrix = torch.stack(sensitivities, dim=0)
    param_weights = sensitivity_matrix.mean(dim=0)
    param_weights = param_weights / torch.clamp(param_weights.mean(), min=1e-8)
    return param_weights.to(device), sensitivity_matrix.numpy(), np.asarray(curve_indices, dtype=np.int64)


def save_sensitivity_artifacts(param_weights, sensitivity_matrix, curve_indices, save_dir, suffix):
    weight_rows = []
    for key, weight in zip(PARAM_KEYS, param_weights.detach().cpu().numpy()):
        weight_rows.append({"param_key": key, "sensitivity_weight": float(weight)})
    pd.DataFrame(weight_rows).to_csv(
        os.path.join(save_dir, "csv", f"param_sensitivity_weights_{suffix}.csv"), index=False
    )

    heatmap = sensitivity_matrix.T
    plt.figure(figsize=(10, 6))
    plt.imshow(heatmap, aspect="auto", cmap="hot", interpolation="nearest")
    plt.xlabel("Curve Point Index")
    plt.ylabel("Parameter Index")
    plt.yticks(range(len(PARAM_KEYS)), PARAM_KEYS)
    x_ticks = np.linspace(0, len(curve_indices) - 1, num=min(6, len(curve_indices)), dtype=int)
    plt.xticks(x_ticks, curve_indices[x_ticks])
    plt.title(r"Jacobian Sensitivity Map: $|\partial S / \partial \theta|$")
    plt.colorbar(label="Mean Absolute Sensitivity")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "img", f"sensitivity_heatmap_{suffix}.png"), dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Helper: evaluate tandem model for one epoch
# ---------------------------------------------------------------------------
def evaluate_tandem_epoch(model, data_loader, device, curve_loss_fn, param_weights, lambda_value):
    model.eval()
    curve_sum = 0.0
    param_sum = 0.0
    total_sum = 0.0
    sample_target = None
    sample_recon = None

    with torch.no_grad():
        for inverse_curve_batch, curve_batch, param_batch in data_loader:
            inverse_curve_batch = inverse_curve_batch.to(device)
            curve_batch = curve_batch.to(device)
            param_batch = param_batch.to(device)

            pred_param_scaled, recon_curve = model(inverse_curve_batch)
            curve_loss = curve_loss_fn(recon_curve, curve_batch)
            param_loss = weighted_param_loss(pred_param_scaled, param_batch, param_weights)
            total_loss = curve_loss + lambda_value * param_loss

            curve_sum += curve_loss.item()
            param_sum += param_loss.item()
            total_sum += total_loss.item()

            if sample_target is None:
                sample_target = curve_batch[0].detach().cpu().numpy()
                sample_recon = recon_curve[0].detach().cpu().numpy()

    num_batches = max(len(data_loader), 1)
    return {
        "curve_loss": curve_sum / num_batches,
        "param_loss": param_sum / num_batches,
        "total_loss": total_sum / num_batches,
        "sample_target": sample_target,
        "sample_recon": sample_recon,
    }


def load_frozen_forward_model(forward_arch, suffix, device):
    forward_dir = os.path.join(PROJECT_ROOT, f"{suffix}_forward_{forward_arch}_FSR")
    forward_path = os.path.join(forward_dir, "model", f"forward_{forward_arch}_best_{suffix}.pth")
    if not os.path.exists(forward_path):
        raise FileNotFoundError(f"Missing forward model: {forward_path}")
    forward_model = build_forward_model(forward_arch).to(device)
    forward_model.load_state_dict(torch.load(forward_path, map_location=device, weights_only=True))
    forward_model.eval()
    for param in forward_model.parameters():
        param.requires_grad = False
    return forward_model, forward_path


# ---------------------------------------------------------------------------
# Forward training
# ---------------------------------------------------------------------------
def train_forward(
    suffix="v3",
    arch="resnetmlp",
    physics_weight=0.01,
    epochs=5000,
    batch_size=128,
    lr=1e-4,
    data_dir=None,
):
    dataset = load_dataset(data_dir=data_dir)
    save_dir = os.path.join(PROJECT_ROOT, f"{suffix}_forward_{arch}_FSR")
    ensure_dirs(save_dir)

    print("Loading data...")
    print("curve_all shape (S11 + S21 + AR):", dataset["curve_all"].shape)
    print("Dataset dir:", data_dir or "default")
    device = get_device()
    print("Using device:", device)
    seed_everything(42)

    train_indices, val_indices = get_split_indices(len(dataset["curve_all"]))
    scaler_path = os.path.join(save_dir, "model", f"param_scaler_{suffix}.pkl")
    _, param_all_scaled = fit_and_save_scaler(dataset["param_all"], train_indices, scaler_path)
    save_indices(save_dir, suffix, train_indices, val_indices)

    train_param = torch.tensor(param_all_scaled[train_indices], dtype=torch.float32)
    train_curve = torch.tensor(dataset["curve_all"][train_indices], dtype=torch.float32)
    val_param = torch.tensor(param_all_scaled[val_indices], dtype=torch.float32)
    val_curve = torch.tensor(dataset["curve_all"][val_indices], dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(train_param, train_curve), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_param, val_curve), batch_size=batch_size, shuffle=False)

    model = build_forward_model(arch).to(device)
    print(f"Total trainable parameters: {count_parameters(model)}")
    mse_loss = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=200, T_mult=2, eta_min=1e-6)

    train_hist, val_hist = [], []
    train_phy_hist, val_phy_hist = [], []
    lr_hist = []
    best_val = float("inf")
    start = time.time()

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_phy = 0.0
        for param_batch, curve_batch in train_loader:
            param_batch = param_batch.to(device)
            curve_batch = curve_batch.to(device)
            optimizer.zero_grad()
            pred_curve = model(param_batch)
            recon_loss = mse_loss(pred_curve, curve_batch)
            phy = physics_loss(pred_curve)
            (recon_loss + physics_weight * phy).backward()
            optimizer.step()
            train_loss += recon_loss.item()
            train_phy += phy.item()

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss /= len(train_loader)
        train_phy /= len(train_loader)
        train_hist.append(train_loss)
        train_phy_hist.append(train_phy)
        lr_hist.append(current_lr)

        model.eval()
        val_loss = 0.0
        val_phy = 0.0
        with torch.no_grad():
            for param_batch, curve_batch in val_loader:
                param_batch = param_batch.to(device)
                curve_batch = curve_batch.to(device)
                pred_curve = model(param_batch)
                val_loss += mse_loss(pred_curve, curve_batch).item()
                val_phy += physics_loss(pred_curve).item()

        val_loss /= len(val_loader)
        val_phy /= len(val_loader)
        val_hist.append(val_loss)
        val_phy_hist.append(val_phy)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                f"Train Physics: {train_phy:.6f}, Val Physics: {val_phy:.6f}, LR: {current_lr:.6e}"
            )
            pd.DataFrame({
                "train_loss": train_hist, "val_loss": val_hist,
                "train_physics_loss": train_phy_hist, "val_physics_loss": val_phy_hist,
                "lr": lr_hist,
            }).to_csv(os.path.join(save_dir, "csv", f"forward_{arch}_{suffix}.csv"), index=False)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "model", f"forward_{arch}_best_{suffix}.pth"))

        if (epoch + 1) % 100 == 0 or epoch == epochs - 1:
            torch.save(model.state_dict(), os.path.join(save_dir, "model", f"forward_{arch}_epoch{epoch + 1}_{suffix}.pth"))

    append_time_log(save_dir, [
        f"Time consuming: {time.time() - start} seconds\n",
        f"Training date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"Dataset dir: {data_dir}\n",
        f"Model parameter count: {count_parameters(model)}\n",
        f"Best val loss: {best_val:.8f}\n",
        f"Best model path: {os.path.join(save_dir, 'model', f'forward_{arch}_best_{suffix}.pth')}\n",
    ])


# ---------------------------------------------------------------------------
# Inverse training
# ---------------------------------------------------------------------------
def train_inverse(
    suffix="v3",
    input_mode="all",
    forward_arch="resnetmlp",
    inverse_arch="multibranch_resnet",
    epochs=5000,
    batch_size=128,
    lr=1e-4,
    dropout=0.1,
    grad_clip=1.0,
    data_dir=None,
    inverse_output="sigmoid",
):
    dataset = load_dataset(data_dir=data_dir)
    curve_input, description = get_inverse_curve_input(dataset, input_mode)
    output_tag = "" if inverse_output == "sigmoid" else f"_{inverse_output}"
    save_dir = os.path.join(PROJECT_ROOT, f"{suffix}_inverse_{inverse_arch}{output_tag}_FSR")
    ensure_dirs(save_dir)

    print("Loading data...")
    print(f"inverse input shape ({description}):", curve_input.shape)
    print("Dataset dir:", data_dir or "default")
    device = get_device()
    print("Using device:", device)
    seed_everything(42)

    train_indices, val_indices = get_split_indices(len(curve_input))
    scaler, param_all_scaled = fit_and_save_scaler(
        dataset["param_all"], train_indices,
        os.path.join(save_dir, "model", f"param_scaler_{suffix}.pkl"),
    )
    save_indices(save_dir, suffix, train_indices, val_indices)

    train_curve = torch.tensor(curve_input[train_indices], dtype=torch.float32)
    train_target_curve = torch.tensor(dataset["curve_all"][train_indices], dtype=torch.float32)
    train_param = torch.tensor(param_all_scaled[train_indices], dtype=torch.float32)
    val_curve = torch.tensor(curve_input[val_indices], dtype=torch.float32)
    val_target_curve = torch.tensor(dataset["curve_all"][val_indices], dtype=torch.float32)
    val_param = torch.tensor(param_all_scaled[val_indices], dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(train_curve, train_target_curve, train_param),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_curve, val_target_curve, val_param),
                            batch_size=batch_size, shuffle=False)

    model = build_inverse_model(inverse_arch, curve_input.shape[1], dropout=dropout, output_activation=inverse_output).to(device)
    forward_model, forward_path = load_frozen_forward_model(forward_arch, suffix, device)
    print(f"Total trainable parameters: {count_parameters(model)}")
    loss_fn = nn.MSELoss()
    curve_loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=200, T_mult=2, eta_min=1e-6)

    train_hist, val_hist, lr_hist = [], [], []
    train_curve_hist, val_curve_hist = [], []
    best_val = float("inf")
    start = time.time()

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_curve_loss = 0.0
        for curve_batch, target_curve_batch, param_batch in train_loader:
            curve_batch = curve_batch.to(device)
            target_curve_batch = target_curve_batch.to(device)
            param_batch = param_batch.to(device)
            optimizer.zero_grad()
            pred_param = model(curve_batch)
            loss = loss_fn(pred_param, param_batch)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            train_loss += loss.item()
            with torch.no_grad():
                phantom_curve = forward_model(pred_param.detach())
                train_curve_loss += curve_loss_fn(phantom_curve, target_curve_batch).item()

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss /= len(train_loader)
        train_curve_loss /= len(train_loader)
        train_hist.append(train_loss)
        train_curve_hist.append(train_curve_loss)
        lr_hist.append(current_lr)

        model.eval()
        val_loss = 0.0
        val_curve_loss = 0.0
        with torch.no_grad():
            for curve_batch, target_curve_batch, param_batch in val_loader:
                curve_batch = curve_batch.to(device)
                target_curve_batch = target_curve_batch.to(device)
                param_batch = param_batch.to(device)
                pred_param = model(curve_batch)
                val_loss += loss_fn(pred_param, param_batch).item()
                phantom_curve = forward_model(pred_param)
                val_curve_loss += curve_loss_fn(phantom_curve, target_curve_batch).item()
        val_loss /= len(val_loader)
        val_curve_loss /= len(val_loader)
        val_hist.append(val_loss)
        val_curve_hist.append(val_curve_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                f"Phantom Curve Train: {train_curve_loss:.6f}, Phantom Curve Val: {val_curve_loss:.6f}, "
                f"LR: {current_lr:.6e}"
            )
            pd.DataFrame({
                "epoch": np.arange(1, len(train_hist) + 1, dtype=np.int32),
                "train_loss": train_hist, "val_loss": val_hist,
                "train_curve_loss": train_curve_hist, "val_curve_loss": val_curve_hist,
                "lr": lr_hist,
            }).to_csv(os.path.join(save_dir, "csv", f"inverse_{inverse_arch}_{suffix}.csv"), index=False)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "model", f"inverse_{inverse_arch}_best_{suffix}.pth"))

        if (epoch + 1) % 100 == 0 or epoch + 1 == epochs or epoch + 1 == epochs // 2:
            torch.save(model.state_dict(), os.path.join(save_dir, "model", f"inverse_{inverse_arch}_{epoch + 1}_{suffix}.pth"))

    best_model = build_inverse_model(inverse_arch, curve_input.shape[1], dropout=dropout, output_activation=inverse_output).to(device)
    best_model.load_state_dict(torch.load(
        os.path.join(save_dir, "model", f"inverse_{inverse_arch}_best_{suffix}.pth"),
        map_location=device, weights_only=True,
    ))
    best_model.eval()

    val_pred_scaled = []
    with torch.no_grad():
        for curve_batch, _, _ in val_loader:
            curve_batch = curve_batch.to(device)
            val_pred_scaled.append(best_model(curve_batch).cpu().numpy())
    val_pred_scaled = np.concatenate(val_pred_scaled, axis=0)

    eval_df = build_eval_table(val_indices, dataset["param_all"][val_indices],
                               scaler.inverse_transform(val_pred_scaled))
    eval_df.to_csv(os.path.join(save_dir, "csv", f"val_pred_params_{suffix}.csv"), index=False)
    eval_df.nsmallest(10, "mean_abs_err").to_csv(
        os.path.join(save_dir, "csv", f"top10_low_error_val_pred_params_{suffix}.csv"), index=False
    )

    append_time_log(save_dir, [
        f"Time consuming: {time.time() - start} seconds\n",
        f"Training date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"Dataset dir: {data_dir}\n",
        f"Input mode: {description}\n",
        f"Forward arch for phantom curve loss: {forward_arch}\n",
        f"Inverse arch: {inverse_arch}\n",
        f"Model parameter count: {count_parameters(model)}\n",
        f"Best val loss: {best_val:.8f}\n",
        f"Best phantom val curve loss: {min(val_curve_hist):.8f}\n",
        f"Frozen forward path: {forward_path}\n",
        f"Best model path: {os.path.join(save_dir, 'model', f'inverse_{inverse_arch}_best_{suffix}.pth')}\n",
    ])


# ---------------------------------------------------------------------------
# Tandem training
# ---------------------------------------------------------------------------
def train_tandem(
    suffix="v3",
    input_mode="all",
    forward_arch="resnetmlp",
    inverse_arch="multibranch_resnet",
    total_epochs=5000,
    tandem_epochs=None,
    inverse_init_epoch=None,
    lambda_init=0.5,
    lambda_final=0.01,
    warmup_epochs=100,
    use_sensitivity_weighting=True,
    sensitivity_samples=500,
    sensitivity_curve_stride=1,
    batch_size=128,
    lr=1e-4,
    dropout=0.1,
    grad_clip=1.0,
    data_dir=None,
    inverse_output="sigmoid",
):
    if tandem_epochs is None:
        tandem_epochs = total_epochs // 2
    if inverse_init_epoch is None:
        inverse_init_epoch = total_epochs // 2

    dataset = load_dataset(data_dir=data_dir)
    inverse_curve_all, description = get_inverse_curve_input(dataset, input_mode)
    output_tag = "" if inverse_output == "sigmoid" else f"_{inverse_output}"
    forward_dir = os.path.join(PROJECT_ROOT, f"{suffix}_forward_{forward_arch}_FSR")
    inverse_dir = os.path.join(PROJECT_ROOT, f"{suffix}_inverse_{inverse_arch}{output_tag}_FSR")
    save_dir = os.path.join(PROJECT_ROOT, f"{suffix}_tandem_inverse_{inverse_arch}{output_tag}_{forward_arch}_FSR")
    ensure_dirs(save_dir)

    scaler_path = os.path.join(forward_dir, "model", f"param_scaler_{suffix}.pkl")
    forward_path = os.path.join(forward_dir, "model", f"forward_{forward_arch}_best_{suffix}.pth")
    inverse_init_path = os.path.join(inverse_dir, "model", f"inverse_{inverse_arch}_{inverse_init_epoch}_{suffix}.pth")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Missing scaler: {scaler_path}")
    if not os.path.exists(forward_path):
        raise FileNotFoundError(f"Missing forward model: {forward_path}")
    if not os.path.exists(inverse_init_path):
        raise FileNotFoundError(f"Missing inverse init checkpoint: {inverse_init_path}")

    param_scaler = joblib.load(scaler_path)
    if not isinstance(param_scaler, MinMaxScaler):
        raise TypeError("Loaded scaler is not a MinMaxScaler")
    param_all_scaled = param_scaler.transform(dataset["param_all"]).astype(np.float32)

    print("Loading data...")
    print(f"tandem inverse input ({description}) shape:", inverse_curve_all.shape)
    print("Dataset dir:", data_dir or "default")
    device = get_device()
    print("Using device:", device)
    seed_everything(42)

    train_indices, val_indices = get_split_indices(len(dataset["curve_all"]))
    save_indices(save_dir, suffix, train_indices, val_indices)

    train_curve = torch.tensor(dataset["curve_all"][train_indices], dtype=torch.float32)
    train_inverse_curve = torch.tensor(inverse_curve_all[train_indices], dtype=torch.float32)
    train_param = torch.tensor(param_all_scaled[train_indices], dtype=torch.float32)
    val_curve = torch.tensor(dataset["curve_all"][val_indices], dtype=torch.float32)
    val_inverse_curve = torch.tensor(inverse_curve_all[val_indices], dtype=torch.float32)
    val_param = torch.tensor(param_all_scaled[val_indices], dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(train_inverse_curve, train_curve, train_param),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_inverse_curve, val_curve, val_param),
                            batch_size=batch_size, shuffle=False)

    forward_model = build_forward_model(forward_arch).to(device)
    forward_model.load_state_dict(torch.load(forward_path, map_location=device, weights_only=True))
    forward_model.eval()
    for param in forward_model.parameters():
        param.requires_grad = False

    forward_stats = validate_forward_accuracy(forward_model, val_param, val_curve, device, save_dir, suffix)
    print("Forward validation stats:", forward_stats)

    if use_sensitivity_weighting:
        sampled_count = min(int(sensitivity_samples), len(train_indices))
        sensitivity_pick = np.random.choice(train_indices, size=sampled_count, replace=False)
        param_sensitivity_weights, sensitivity_matrix, curve_indices = compute_param_sensitivity_weights(
            forward_model, param_all_scaled[sensitivity_pick],
            device=device, curve_stride=sensitivity_curve_stride,
        )
        save_sensitivity_artifacts(param_sensitivity_weights, sensitivity_matrix, curve_indices, save_dir, suffix)
    else:
        param_sensitivity_weights = torch.ones(len(PARAM_KEYS), dtype=torch.float32, device=device)
        save_sensitivity_artifacts(
            param_sensitivity_weights,
            np.ones((CURVE_DIM, len(PARAM_KEYS)), dtype=np.float32),
            np.arange(CURVE_DIM, dtype=np.int64),
            save_dir, suffix,
        )

    inverse_model = build_inverse_model(inverse_arch, inverse_curve_all.shape[1], dropout=dropout, output_activation=inverse_output).to(device)
    inverse_model.load_state_dict(torch.load(inverse_init_path, map_location=device, weights_only=True))
    print(f"Loaded inverse init weights from: {inverse_init_path}")

    tandem_model = TandemNet(inverse_model=inverse_model, forward_model=forward_model).to(device)
    print(f"Trainable inverse parameters: {count_parameters(inverse_model)}")

    curve_loss_fn = nn.MSELoss()
    optimizer = optim.Adam(inverse_model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=200, T_mult=2, eta_min=1e-6)

    epoch_hist = []
    train_curve_hist, val_curve_hist = [], []
    train_param_hist, val_param_hist = [], []
    train_total_hist, val_total_hist = [], []
    lambda_hist, lr_hist = [], []
    best_val_curve = float("inf")
    start = time.time()

    init_lambda = get_lambda_schedule(0, tandem_epochs, lambda_init, lambda_final, warmup_epochs)
    init_train_metrics = evaluate_tandem_epoch(
        tandem_model, train_loader, device, curve_loss_fn, param_sensitivity_weights, init_lambda,
    )
    init_val_metrics = evaluate_tandem_epoch(
        tandem_model, val_loader, device, curve_loss_fn, param_sensitivity_weights, init_lambda,
    )

    epoch_hist.append(int(inverse_init_epoch))
    train_curve_hist.append(init_train_metrics["curve_loss"])
    val_curve_hist.append(init_val_metrics["curve_loss"])
    train_param_hist.append(init_train_metrics["param_loss"])
    val_param_hist.append(init_val_metrics["param_loss"])
    train_total_hist.append(init_train_metrics["total_loss"])
    val_total_hist.append(init_val_metrics["total_loss"])
    lambda_hist.append(float(init_lambda))
    lr_hist.append(float(optimizer.param_groups[0]["lr"]))

    pd.DataFrame({
        "epoch": epoch_hist,
        "train_curve_loss": train_curve_hist, "val_curve_loss": val_curve_hist,
        "train_param_loss": train_param_hist, "val_param_loss": val_param_hist,
        "train_total_loss": train_total_hist, "val_total_loss": val_total_hist,
        "lambda_param": lambda_hist, "lr": lr_hist,
        "inverse_init_epoch": inverse_init_epoch, "total_epochs_reference": total_epochs,
    }).to_csv(os.path.join(save_dir, "csv", f"tandem_inverse_{inverse_arch}_{forward_arch}_{suffix}.csv"), index=False)

    for epoch in range(tandem_epochs):
        current_lambda = get_lambda_schedule(epoch, tandem_epochs, lambda_init, lambda_final, warmup_epochs)
        tandem_model.train()
        train_curve_loss = 0.0
        train_param_loss = 0.0
        train_total_loss = 0.0

        for inverse_curve_batch, curve_batch, param_batch in train_loader:
            inverse_curve_batch = inverse_curve_batch.to(device)
            curve_batch = curve_batch.to(device)
            param_batch = param_batch.to(device)
            optimizer.zero_grad()
            pred_param_scaled, recon_curve = tandem_model(inverse_curve_batch)
            curve_loss = curve_loss_fn(recon_curve, curve_batch)
            param_loss = weighted_param_loss(pred_param_scaled, param_batch, param_sensitivity_weights)
            total_loss = curve_loss + current_lambda * param_loss
            total_loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(inverse_model.parameters(), max_norm=grad_clip)
            optimizer.step()
            train_curve_loss += curve_loss.item()
            train_param_loss += param_loss.item()
            train_total_loss += total_loss.item()

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        current_epoch = int(inverse_init_epoch + epoch + 1)
        epoch_hist.append(current_epoch)
        train_curve_hist.append(train_curve_loss / len(train_loader))
        train_param_hist.append(train_param_loss / len(train_loader))
        train_total_hist.append(train_total_loss / len(train_loader))
        lambda_hist.append(current_lambda)
        lr_hist.append(current_lr)

        tandem_model.eval()
        val_curve_loss = 0.0
        val_param_loss = 0.0
        val_total_loss = 0.0
        sample_target = None
        sample_recon = None
        with torch.no_grad():
            for inverse_curve_batch, curve_batch, param_batch in val_loader:
                inverse_curve_batch = inverse_curve_batch.to(device)
                curve_batch = curve_batch.to(device)
                param_batch = param_batch.to(device)
                pred_param_scaled, recon_curve = tandem_model(inverse_curve_batch)
                curve_loss = curve_loss_fn(recon_curve, curve_batch)
                param_loss = weighted_param_loss(pred_param_scaled, param_batch, param_sensitivity_weights)
                total_loss = curve_loss + current_lambda * param_loss
                val_curve_loss += curve_loss.item()
                val_param_loss += param_loss.item()
                val_total_loss += total_loss.item()
                if sample_target is None:
                    sample_target = curve_batch[0].detach().cpu().numpy()
                    sample_recon = recon_curve[0].detach().cpu().numpy()

        val_curve_hist.append(val_curve_loss / len(val_loader))
        val_param_hist.append(val_param_loss / len(val_loader))
        val_total_hist.append(val_total_loss / len(val_loader))

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch [{current_epoch}/{total_epochs}] (tandem {epoch + 1}/{tandem_epochs}), "
                f"Train Curve Loss: {train_curve_hist[-1]:.6f}, Val Curve Loss: {val_curve_hist[-1]:.6f}, "
                f"Train Param Loss: {train_param_hist[-1]:.6f}, Val Param Loss: {val_param_hist[-1]:.6f}, "
                f"lambda={current_lambda:.4f}, lr={current_lr:.6e}"
            )
            pd.DataFrame({
                "epoch": epoch_hist,
                "train_curve_loss": train_curve_hist, "val_curve_loss": val_curve_hist,
                "train_param_loss": train_param_hist, "val_param_loss": val_param_hist,
                "train_total_loss": train_total_hist, "val_total_loss": val_total_hist,
                "lambda_param": lambda_hist, "lr": lr_hist,
                "inverse_init_epoch": inverse_init_epoch, "total_epochs_reference": total_epochs,
            }).to_csv(os.path.join(save_dir, "csv", f"tandem_inverse_{inverse_arch}_{forward_arch}_{suffix}.csv"), index=False)

        if val_curve_hist[-1] < best_val_curve:
            best_val_curve = val_curve_hist[-1]
            torch.save(inverse_model.state_dict(), os.path.join(save_dir, "model", f"tandem_inverse_best_{suffix}.pth"))
            plot_reconstruction(FREQ_GRID, sample_target, sample_recon,
                               os.path.join(save_dir, "img", f"best_val_reconstruction_{suffix}.png"),
                               f"Best Validation Reconstruction ({inverse_arch} -> {forward_arch})")

        if (epoch + 1) % 100 == 0 or epoch + 1 == tandem_epochs:
            torch.save(inverse_model.state_dict(), os.path.join(save_dir, "model", f"tandem_inverse_{epoch + 1}_{suffix}.pth"))

    best_model = build_inverse_model(inverse_arch, inverse_curve_all.shape[1], dropout=dropout, output_activation=inverse_output).to(device)
    best_model.load_state_dict(torch.load(
        os.path.join(save_dir, "model", f"tandem_inverse_best_{suffix}.pth"),
        map_location=device, weights_only=True,
    ))
    best_model.eval()

    val_pred_scaled = []
    with torch.no_grad():
        for inverse_curve_batch, _, _ in val_loader:
            inverse_curve_batch = inverse_curve_batch.to(device)
            val_pred_scaled.append(best_model(inverse_curve_batch).cpu().numpy())
    val_pred_scaled = np.concatenate(val_pred_scaled, axis=0)

    eval_df = build_eval_table(val_indices, dataset["param_all"][val_indices],
                               param_scaler.inverse_transform(val_pred_scaled))
    eval_df.to_csv(os.path.join(save_dir, "csv", f"val_pred_params_{suffix}.csv"), index=False)
    eval_df.nsmallest(10, "mean_abs_err").to_csv(
        os.path.join(save_dir, "csv", f"top10_low_error_val_pred_params_{suffix}.csv"), index=False
    )

    append_time_log(save_dir, [
        f"Time consuming: {time.time() - start} seconds\n",
        f"Training date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"Dataset dir: {data_dir}\n",
        f"Forward arch: {forward_arch}\n",
        f"Inverse arch: {inverse_arch}\n",
        f"Inverse input mode: {description}\n",
        f"Total epochs reference: {total_epochs}\n",
        f"Tandem epochs: {tandem_epochs}\n",
        f"Inverse init epoch: {inverse_init_epoch}\n",
        f"Sensitivity weighting: {use_sensitivity_weighting}\n",
        f"Lambda init: {lambda_init}\n", f"Lambda final: {lambda_final}\n",
        f"Warmup epochs: {warmup_epochs}\n",
        f"Trainable inverse parameter count: {count_parameters(inverse_model)}\n",
        f"Best val curve loss: {best_val_curve:.8f}\n",
        f"Forward validation overall MAE: {forward_stats['Overall_MAE']:.8f}\n",
        f"Best inverse path: {os.path.join(save_dir, 'model', f'tandem_inverse_best_{suffix}.pth')}\n",
    ])
