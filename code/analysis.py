"""Post-training analysis: loss plotting and parameter-gap case selection."""

import os

import numpy as np
import pandas as pd

from models import PARAM_KEYS, FREQ_GRID
from utils import (
    PROJECT_ROOT,
    apply_ieee_loss_style,
    build_cst_param_triplets,
    build_curve_metric_df,
    decorate_stage_axis,
    load_dataset,
    plot_raw_and_smooth,
    predict_curves_from_phys_params,
    save_single_column_figure,
    style_legend_with_backdrop,
)
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Loss comparison plot
# ---------------------------------------------------------------------------
def plot_loss_compare(
    forward_arch="resnetmlp",
    inverse_arch="multibranch_resnet",
    suffix="v3",
    inverse_output="linear",
    inverse_csv=None,
    tandem_csv=None,
    forward_csv=None,
    out_dir=None,
    smooth_window=61,
):
    output_tag = "" if inverse_output == "sigmoid" else f"_{inverse_output}"
    if inverse_csv is None:
        inverse_csv = os.path.join(
            PROJECT_ROOT, f"{suffix}_inverse_{inverse_arch}{output_tag}_FSR",
            "csv", f"inverse_{inverse_arch}_{suffix}.csv",
        )
    if tandem_csv is None:
        tandem_csv = os.path.join(
            PROJECT_ROOT, f"{suffix}_tandem_inverse_{inverse_arch}{output_tag}_{forward_arch}_FSR",
            "csv", f"tandem_inverse_{inverse_arch}_{forward_arch}_{suffix}.csv",
        )
    if forward_csv is None:
        forward_csv = os.path.join(
            PROJECT_ROOT, f"{suffix}_forward_{forward_arch}_FSR", "csv", f"forward_{forward_arch}_{suffix}.csv"
        )
    if out_dir is None:
        out_dir = os.path.join(
            PROJECT_ROOT, f"{suffix}_compare_inverse_tandem_{inverse_arch}{output_tag}_{forward_arch}_FSR"
        )

    os.makedirs(os.path.join(out_dir, "img"), exist_ok=True)
    apply_ieee_loss_style()
    inverse_df = pd.read_csv(inverse_csv)
    tandem_df = pd.read_csv(tandem_csv)
    forward_df = pd.read_csv(forward_csv)

    inverse_epochs = (
        inverse_df["epoch"].to_numpy() if "epoch" in inverse_df.columns
        else np.arange(1, len(inverse_df) + 1)
    )
    tandem_epochs = (
        tandem_df["epoch"].to_numpy() if "epoch" in tandem_df.columns
        else np.arange(1, len(tandem_df) + 1)
    )
    total_epochs = int(max(inverse_epochs.max(), tandem_epochs.max()))
    split_epoch = (
        int(tandem_df["inverse_init_epoch"].iloc[0])
        if "inverse_init_epoch" in tandem_df.columns
        else total_epochs // 2
    )
    forward_epochs = np.arange(1, len(forward_df) + 1, dtype=np.int32)
    stage1_mask = inverse_epochs <= split_epoch
    has_phantom_curve = {"train_curve_loss", "val_curve_loss"}.issubset(inverse_df.columns)

    # --- Parameter loss figure ---
    fig_param, ax_param = plt.subplots(figsize=(3.5, 2.4))
    plot_raw_and_smooth(ax_param, inverse_epochs, inverse_df["train_loss"], "#4C78A8",
                        "Inverse Train", "-", smooth_window=smooth_window)
    plot_raw_and_smooth(ax_param, inverse_epochs, inverse_df["val_loss"], "#4C78A8",
                        "Inverse Valid", "--", smooth_window=smooth_window)
    plot_raw_and_smooth(ax_param, tandem_epochs, tandem_df["train_param_loss"], "#E45756",
                        "Tandem Train", "-", smooth_window=smooth_window)
    plot_raw_and_smooth(ax_param, tandem_epochs, tandem_df["val_param_loss"], "#E45756",
                        "Tandem Valid", "--", smooth_window=smooth_window)
    ax_param.set_yscale("log")
    ax_param.set_xlabel("Epoch")
    ax_param.set_ylabel("Parameter Loss")
    decorate_stage_axis(ax_param, split_epoch, total_epochs)
    legend_param = ax_param.legend(loc="upper right", frameon=True, ncol=2, columnspacing=0.9, handlelength=1.8)
    style_legend_with_backdrop(legend_param)
    fig_param.tight_layout(pad=0.4)
    save_single_column_figure(fig_param, os.path.join(out_dir, "img", f"inverse_tandem_param_loss_compare_{forward_arch}_{suffix}.png"))
    save_single_column_figure(fig_param, os.path.join(out_dir, "img", f"inverse_tandem_loss_compare_{forward_arch}_{suffix}.png"))
    plt.close(fig_param)

    # --- Curve / total loss figure ---
    fig_tandem, ax_tandem = plt.subplots(figsize=(3.5, 2.4))
    if has_phantom_curve and np.any(stage1_mask):
        plot_raw_and_smooth(ax_tandem, inverse_epochs[stage1_mask],
                            inverse_df.loc[stage1_mask, "train_curve_loss"],
                            "#54A24B", "Curve Train", "-", smooth_window=smooth_window)
        plot_raw_and_smooth(ax_tandem, inverse_epochs[stage1_mask],
                            inverse_df.loc[stage1_mask, "val_curve_loss"],
                            "#54A24B", "Curve Valid", "--", smooth_window=smooth_window)
    stage2_ct_label = "_nolegend_" if has_phantom_curve and np.any(stage1_mask) else "Curve Train"
    stage2_cv_label = "_nolegend_" if has_phantom_curve and np.any(stage1_mask) else "Curve Valid"
    plot_raw_and_smooth(ax_tandem, tandem_epochs, tandem_df["train_curve_loss"], "#54A24B",
                        stage2_ct_label, "-", smooth_window=smooth_window)
    plot_raw_and_smooth(ax_tandem, tandem_epochs, tandem_df["val_curve_loss"], "#54A24B",
                        stage2_cv_label, "--", smooth_window=smooth_window)
    plot_raw_and_smooth(ax_tandem, tandem_epochs, tandem_df["train_total_loss"], "#B279A2",
                        "Total Train", "-", smooth_window=smooth_window)
    plot_raw_and_smooth(ax_tandem, tandem_epochs, tandem_df["val_total_loss"], "#B279A2",
                        "Total Valid", "--", smooth_window=smooth_window)
    ax_tandem.set_yscale("log")
    ax_tandem.set_xlabel("Epoch")
    ax_tandem.set_ylabel("Curve / Total Loss")
    decorate_stage_axis(ax_tandem, split_epoch, total_epochs)
    legend_tandem = ax_tandem.legend(loc="upper right", frameon=True, ncol=2, columnspacing=0.9, handlelength=1.8)
    style_legend_with_backdrop(legend_tandem)
    fig_tandem.tight_layout(pad=0.4)
    save_single_column_figure(fig_tandem, os.path.join(out_dir, "img", f"tandem_reconstruction_loss_compare_{forward_arch}_{suffix}.png"))
    plt.close(fig_tandem)

    # --- Forward loss figure ---
    fig_forward, ax_forward = plt.subplots(figsize=(3.5, 2.4))
    plot_raw_and_smooth(ax_forward, forward_epochs, forward_df["train_loss"], "#F58518",
                        "Train", "-", smooth_window=smooth_window)
    plot_raw_and_smooth(ax_forward, forward_epochs, forward_df["val_loss"], "#72B7B2",
                        "Valid", "--", smooth_window=smooth_window)
    ax_forward.set_yscale("log")
    ax_forward.set_xlabel("Epoch")
    ax_forward.set_ylabel("Forward Loss")
    ax_forward.set_xlim(0, int(forward_epochs.max()))
    ax_forward.set_xticks([0, 1000, 2000, 3000, 4000, int(forward_epochs.max())])
    ax_forward.tick_params(direction="in", which="both")
    ax_forward.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.25)
    legend_forward = ax_forward.legend(loc="upper right", frameon=True, ncol=1, handlelength=2.0)
    style_legend_with_backdrop(legend_forward)
    fig_forward.tight_layout(pad=0.4)
    save_single_column_figure(fig_forward, os.path.join(out_dir, "img", f"forward_loss_compare_{forward_arch}_{suffix}.png"))
    plt.close(fig_forward)


# ---------------------------------------------------------------------------
# Parameter gap case selection
# ---------------------------------------------------------------------------
def select_param_gap_cases(
    forward_arch="resnetmlp",
    inverse_arch="multibranch_resnet",
    suffix="v3",
    inverse_output="linear",
    inverse_csv=None,
    tandem_csv=None,
    out_dir=None,
    top_params=3,
    top_k=8,
    data_dir=None,
):
    output_tag = "" if inverse_output == "sigmoid" else f"_{inverse_output}"
    if inverse_csv is None:
        inverse_csv = os.path.join(
            PROJECT_ROOT, f"{suffix}_inverse_{inverse_arch}{output_tag}_FSR",
            "csv", f"val_pred_params_{suffix}.csv",
        )
    if tandem_csv is None:
        tandem_csv = os.path.join(
            PROJECT_ROOT, f"{suffix}_tandem_inverse_{inverse_arch}{output_tag}_{forward_arch}_FSR",
            "csv", f"val_pred_params_{suffix}.csv",
        )
    if out_dir is None:
        out_dir = os.path.join(
            PROJECT_ROOT, f"{suffix}_compare_inverse_tandem_{inverse_arch}{output_tag}_{forward_arch}_FSR"
        )

    os.makedirs(os.path.join(out_dir, "csv"), exist_ok=True)
    inverse_df = pd.read_csv(inverse_csv).sort_values("sample_index").reset_index(drop=True)
    tandem_df = pd.read_csv(tandem_csv).sort_values("sample_index").reset_index(drop=True)
    merged = inverse_df.merge(tandem_df, on="sample_index", suffixes=("_inverse", "_tandem"))

    mean_gap_rows = []
    for key in PARAM_KEYS:
        pred_gap = np.abs(merged[f"pred_{key}_inverse"] - merged[f"pred_{key}_tandem"])
        inverse_err = np.abs(merged[f"pred_{key}_inverse"] - merged[f"gt_{key}_inverse"])
        tandem_err = np.abs(merged[f"pred_{key}_tandem"] - merged[f"gt_{key}_tandem"])
        mean_gap_rows.append({
            "param_key": key,
            "mean_abs_pred_gap": float(pred_gap.mean()),
            "mean_abs_inverse_err": float(inverse_err.mean()),
            "mean_abs_tandem_err": float(tandem_err.mean()),
            "mean_err_improvement": float((inverse_err - tandem_err).mean()),
        })
    summary_df = pd.DataFrame(mean_gap_rows).sort_values(
        ["mean_abs_pred_gap", "mean_err_improvement"], ascending=[False, False]
    )
    summary_df.to_csv(os.path.join(out_dir, "csv", f"param_gap_summary_{suffix}.csv"), index=False)

    selected_params = summary_df["param_key"].head(top_params).tolist()
    gap_columns = []
    improvement_columns = []
    for key in selected_params:
        gt_col = f"gt_{key}_inverse"
        inv_col = f"pred_{key}_inverse"
        tan_col = f"pred_{key}_tandem"
        gt_range = merged[gt_col].max() - merged[gt_col].min()
        denom = gt_range if gt_range > 1e-8 else 1.0
        merged[f"pred_gap_{key}"] = np.abs(merged[inv_col] - merged[tan_col])
        merged[f"norm_gap_{key}"] = merged[f"pred_gap_{key}"] / denom
        merged[f"improve_{key}"] = (
            np.abs(merged[inv_col] - merged[gt_col])
            - np.abs(merged[tan_col] - merged[f"gt_{key}_tandem"])
        )
        gap_columns.append(f"norm_gap_{key}")
        improvement_columns.append(f"improve_{key}")

    merged["selected_gap_score"] = merged[gap_columns].mean(axis=1)
    merged["selected_improvement"] = merged[improvement_columns].mean(axis=1)
    merged["overall_inverse_mae"] = merged[[f"abs_err_{key}_inverse" for key in PARAM_KEYS]].mean(axis=1)
    merged["overall_tandem_mae"] = merged[[f"abs_err_{key}_tandem" for key in PARAM_KEYS]].mean(axis=1)

    dataset = load_dataset(data_dir=data_dir)
    sample_indices = merged["sample_index"].to_numpy(dtype=np.int64)
    target_curves = dataset["curve_all"][sample_indices]
    inverse_param_phys = merged[[f"pred_{key}_inverse" for key in PARAM_KEYS]].to_numpy(dtype=np.float32)
    tandem_param_phys = merged[[f"pred_{key}_tandem" for key in PARAM_KEYS]].to_numpy(dtype=np.float32)
    inverse_curve_pred = predict_curves_from_phys_params(inverse_param_phys, suffix=suffix, forward_arch=forward_arch)
    tandem_curve_pred = predict_curves_from_phys_params(tandem_param_phys, suffix=suffix, forward_arch=forward_arch)

    merged = pd.concat([
        merged.reset_index(drop=True),
        build_curve_metric_df(target_curves, inverse_curve_pred, "inverse"),
        build_curve_metric_df(target_curves, tandem_curve_pred, "tandem"),
    ], axis=1)
    merged["curve_mae_improvement"] = merged["inverse_curve_mae"] - merged["tandem_curve_mae"]
    merged["s11_mae_improvement"] = merged["inverse_s11_mae"] - merged["tandem_s11_mae"]
    merged["s21_mae_improvement"] = merged["inverse_s21_mae"] - merged["tandem_s21_mae"]
    merged["ar_mae_improvement"] = merged["inverse_ar_mae"] - merged["tandem_ar_mae"]
    merged["param_mae_gap"] = merged["overall_tandem_mae"] - merged["overall_inverse_mae"]
    merged["storyline_flag"] = (
        (merged["curve_mae_improvement"] > 0)
        & (merged["s21_mae_improvement"] > 0)
        & (merged["ar_mae_improvement"] > 0)
        & (merged["param_mae_gap"] >= 0)
    )
    merged.to_csv(os.path.join(out_dir, "csv", f"all_param_gap_curve_metrics_{suffix}.csv"), index=False)

    top_cases = merged.sort_values(
        ["storyline_flag", "curve_mae_improvement", "s21_mae_improvement",
         "ar_mae_improvement", "selected_gap_score"],
        ascending=[False, False, False, False, False],
    ).head(top_k).copy()

    build_cst_param_triplets(top_cases).to_csv(
        os.path.join(out_dir, "csv", f"top_cst_param_triplets_{suffix}.csv"), index=False
    )
    top_cases.to_csv(os.path.join(out_dir, "csv", f"top_cst_story_cases_{suffix}.csv"), index=False)
    pd.DataFrame([{
        "forward_arch": forward_arch,
        "inverse_arch": inverse_arch,
        "data_dir": data_dir,
        "selected_params": ",".join(selected_params),
        "top_k": int(top_k),
    }]).to_csv(os.path.join(out_dir, "csv", f"selected_params_{suffix}.csv"), index=False)
