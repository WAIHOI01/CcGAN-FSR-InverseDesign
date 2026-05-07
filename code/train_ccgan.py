# ============================================
# CcGAN for FSR (S11 / S21 / AR) with vicinal labels
# 你要求的最终版本：
#   1) 取消 smooth loss
#   2) 加入物理 Loss： (S11^2 + S21^2 + AR - 1)^2  -> 能量守恒
#   3) G 输出 3 通道 (S11,S21,AR)，内部 Sigmoid
#   4) D 输入 (spec 3通道 + label map)，D 内部 label 归一化 (/MAX_IDX)
#   5) 保留 vicinal 搜索（粗桶+精筛）选择 real 样本（hard/soft）
#   6) 画图时同时画生成的 S11/S21/AR
#   7) Windows 安全入口保护（避免 DataLoader spawn 问题）
# ============================================

import os
import time
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils import spectral_norm

# ======================
# 0. 常量
# ======================
MAX_IDX = 140.0
L_OUT = 141


# ======================
# 1) label 修复工具
# ======================
def fix_intervals_and_overlap(y4: np.ndarray, max_idx: float) -> np.ndarray:
    y = np.asarray(y4, dtype=np.float32).copy()
    y = np.clip(y, 0.0, max_idx)

    # pass: [0,1], absorb: [2,3]
    if y[0] > y[1]:
        y[0], y[1] = y[1], y[0]
    if y[2] > y[3]:
        y[2], y[3] = y[3], y[2]
    return np.clip(y, 0.0, max_idx)


def fix_batch_y4(Y: np.ndarray, max_idx: float) -> np.ndarray:
    out = np.zeros_like(Y, dtype=np.float32)
    for i in range(Y.shape[0]):
        out[i] = fix_intervals_and_overlap(Y[i], max_idx=max_idx)
    return out


# ======================
# 2) Vicinal bucket（粗桶+精筛）
# ======================
def build_buckets(train_y4_np, bin_w=2.0):
    ps, pe, aS, aE = train_y4_np[:, 0], train_y4_np[:, 1], train_y4_np[:, 2], train_y4_np[:, 3]
    cp_p = 0.5 * (ps + pe)
    cp_a = 0.5 * (aS + aE)
    bp = np.floor(cp_p / bin_w).astype(np.int32)
    ba = np.floor(cp_a / bin_w).astype(np.int32)

    buckets = defaultdict(list)
    for i in range(train_y4_np.shape[0]):
        buckets[(int(bp[i]), int(ba[i]))].append(i)
    return buckets


def query_candidates(buckets, y, bin_w=2.0, r_bins=1):
    cp_p = 0.5 * (y[0] + y[1])
    cp_a = 0.5 * (y[2] + y[3])
    bp = int(np.floor(cp_p / bin_w))
    ba = int(np.floor(cp_a / bin_w))

    cand = []
    for dp in range(-r_bins, r_bins + 1):
        for da in range(-r_bins, r_bins + 1):
            cand.extend(buckets.get((bp + dp, ba + da), []))
    return np.array(cand, dtype=np.int64)


def hard_filter(train_y4_np, cand, t, kappa):
    if cand.size == 0:
        return cand
    mask = np.all(np.abs(train_y4_np[cand] - t[None, :]) <= kappa, axis=1)
    return cand[mask]


def soft_filter(train_y4_np, cand, t, th):
    if cand.size == 0:
        return cand
    d2 = np.sum((train_y4_np[cand] - t[None, :]) ** 2, axis=1)
    return cand[d2 <= th]


def create_smooth_mask(start_idx, end_idx, length=141, temperature=5.0):
    """
    Generate a 1D soft continuous spatial mask with sigmoid transitions.
    """
    B = start_idx.size(0)
    device = start_idx.device
    grid = torch.arange(length, device=device, dtype=torch.float32).view(1, length).expand(B, -1)
    mask = torch.sigmoid(temperature * (grid - start_idx)) * torch.sigmoid(temperature * (end_idx - grid))
    return mask  # (B, 141)


# ======================
# 4) Generator：输出 3 通道 (S11,S21,AR)，Sigmoid
# ======================
class Generator(nn.Module):
    def __init__(self, noise_dim=14 * 4, out_len=141):
        super().__init__()
        self.out_len = int(out_len)

        self.l1_len = 9
        self.base_ch = 256

        self.fc = nn.Linear(noise_dim, self.base_ch * self.l1_len)

        # 9 -> 18. Add +2 channels for mask injection.
        self.up1 = nn.ConvTranspose1d(self.base_ch + 2, 128, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(128)

        # 18 -> 36. Add +2 channels for mask injection.
        self.up2 = nn.ConvTranspose1d(128 + 2, 64, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(64)

        # 36 -> 72. Add +2 channels for mask injection.
        self.up3 = nn.ConvTranspose1d(64 + 2, 32, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm1d(32)

        # 72 -> 144 (cropped to 141). Add +2 channels for mask injection.
        self.up4 = nn.ConvTranspose1d(32 + 2, 16, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn4 = nn.BatchNorm1d(16)

        # Output 2 channels (S21, AR); S11 computed by physical hard constraint.
        self.conv_out = nn.Conv1d(16 + 2, 2, kernel_size=3, padding=1)
        self.act = nn.Sigmoid()

    def forward(self, noise, bandpass, bandabsorb):
        B = noise.size(0)

        # Create base masks (141) from raw float indices
        mask_pass = create_smooth_mask(bandpass[:, 0:1], bandpass[:, 1:2])
        mask_abs  = create_smooth_mask(bandabsorb[:, 0:1], bandabsorb[:, 1:2])
        mask_141  = torch.stack([mask_pass, mask_abs], dim=1)  # (B, 2, 141)

        # Downscale mask for each resolution block
        m9  = F.adaptive_avg_pool1d(mask_141, 9)
        m18 = F.adaptive_avg_pool1d(mask_141, 18)
        m36 = F.adaptive_avg_pool1d(mask_141, 36)
        m72 = F.adaptive_avg_pool1d(mask_141, 72)

        h = self.fc(noise).view(B, self.base_ch, self.l1_len)

        h = torch.cat([h, m9], dim=1)
        h = F.leaky_relu(self.bn1(self.up1(h)), 0.2, inplace=True)

        h = torch.cat([h, m18], dim=1)
        h = F.leaky_relu(self.bn2(self.up2(h)), 0.2, inplace=True)

        h = torch.cat([h, m36], dim=1)
        h = F.leaky_relu(self.bn3(self.up3(h)), 0.2, inplace=True)

        h = torch.cat([h, m72], dim=1)
        h = F.leaky_relu(self.bn4(self.up4(h)), 0.2, inplace=True)

        m144 = F.adaptive_avg_pool1d(mask_141, h.size(2))
        h = torch.cat([h, m144], dim=1)
        s21_ar = self.act(self.conv_out(h))[:, :, :self.out_len]  # (B,2,141)

        # Hard physical constraint for S11: sqrt(clip(1 - s21^2 - ar, 0, 1))
        # Adding 1e-8 for numeric stability during grad calc
        s11 = torch.sqrt(torch.clamp(1.0 - s21_ar[:, 0:1, :]**2 - s21_ar[:, 1:2, :], 0.0, 1.0) + 1e-8)
        return torch.cat([s11, s21_ar], dim=1)  # (B,3,141) S11,S21,AR


# ======================
# 5) Discriminator：谱归一化，输入 spec(3通道)+label_map(4通道)
# ======================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_ch = 64

        # Input 4 channels: 2(spec, 不含S11) + 2(spatial masks)
        self.conv1 = spectral_norm(nn.Conv1d(4, self.base_ch, 4, 2, 1))            # 141 -> 70
        self.conv2 = spectral_norm(nn.Conv1d(self.base_ch, self.base_ch * 2, 4, 2, 1))     # 70 -> 35
        self.conv3 = spectral_norm(nn.Conv1d(self.base_ch * 2, self.base_ch * 4, 4, 2, 1)) # 35 -> 17
        self.conv4 = spectral_norm(nn.Conv1d(self.base_ch * 4, self.base_ch * 8, 4, 2, 1)) # 17 -> 8

        self.flatten_dim = self.base_ch * 8 * 8
        self.fc = spectral_norm(nn.Linear(self.flatten_dim, 1))  # 输出 logit

    def forward(self, spec, bandpass, bandabsorb):
        # spec: (B,2,141) covering only S21 and AR
        
        # 1. Generate spatial masks dynamically using labels
        mask_pass = create_smooth_mask(bandpass[:, 0:1], bandpass[:, 1:2])
        mask_abs  = create_smooth_mask(bandabsorb[:, 0:1], bandabsorb[:, 1:2])
        mask_141  = torch.stack([mask_pass, mask_abs], dim=1) # (B, 2, 141)

        # 2. Concat 141-L masks with generated and real 141-L spectrum features
        x_in = torch.cat([spec, mask_141], dim=1)  # (B,4,141)

        h = F.leaky_relu(self.conv1(x_in), 0.2, inplace=True)
        h = F.leaky_relu(self.conv2(h), 0.2, inplace=True)
        h = F.leaky_relu(self.conv3(h), 0.2, inplace=True)
        h = F.leaky_relu(self.conv4(h), 0.2, inplace=True)

        h = h.view(h.size(0), -1)
        return self.fc(h)  # (B,1) logit


# ======================
# 6) 画图：生成/真实 S11,S21,AR 都画
# ======================
def plot_one_compare(epoch, epochs, G,
                     train_y4, S11_parameter, S21_parameter, AR_parameter,
                     threshold_type, kappa, nonzero_soft_weight_threshold,
                     kernel_sigmas, save_dir, device):
    G.eval()
    N_all = train_y4.shape[0]

    idx = np.random.randint(0, N_all)
    y_raw = train_y4[idx].astype(np.float32).copy()

    eps = np.random.normal(0.0, kernel_sigmas, size=(4,)).astype(np.float32)
    y_target = fix_intervals_and_overlap(np.clip(y_raw + eps, 0.0, MAX_IDX), max_idx=MAX_IDX)

    # 找 real
    if threshold_type == "hard":
        mask = np.all(np.abs(train_y4 - y_target[None, :]) <= kappa, axis=1)
        idx_vic = np.where(mask)[0]
    else:
        th = -np.log(nonzero_soft_weight_threshold) / kappa
        d2 = np.sum((train_y4 - y_target[None, :]) ** 2, axis=1)
        idx_vic = np.where(d2 <= th)[0]

    if len(idx_vic) > 0:
        idx_real = int(np.random.choice(idx_vic))
    else:
        d2 = np.sum((train_y4 - y_target[None, :]) ** 2, axis=1)
        idx_real = int(np.argmin(d2))

    y_real = train_y4[idx_real].astype(np.float32).copy()

    real_S11 = S11_parameter[idx_real].detach().cpu().numpy()
    real_S21 = S21_parameter[idx_real].detach().cpu().numpy()
    real_AR  = AR_parameter[idx_real].detach().cpu().numpy()

    # 生成 (B=1)
    noise = torch.randn(1, 14 * 4, device=device)
    y_t = torch.from_numpy(y_target).float().to(device).view(1, 4)

    with torch.no_grad():
        gen_spec = G(noise, y_t[:, :2], y_t[:, 2:])  # (1,3,141)

    gen_S11 = gen_spec[0, 0, :].detach().cpu().numpy()
    gen_S21 = gen_spec[0, 1, :].detach().cpu().numpy()
    gen_AR  = gen_spec[0, 2, :].detach().cpu().numpy()

    # 坐标：2~16 GHz
    x_list = np.linspace(2, 16, L_OUT)

    def idx_to_ghz(v):
        return float(v) * 0.1 + 2.0

    pass_s_t, pass_e_t, abs_s_t, abs_e_t = y_target.tolist()
    pass_s_r, pass_e_r, abs_s_r, abs_e_r = y_real.tolist()

    pass_s_t_g, pass_e_t_g = idx_to_ghz(pass_s_t), idx_to_ghz(pass_e_t)
    abs_s_t_g,  abs_e_t_g  = idx_to_ghz(abs_s_t),  idx_to_ghz(abs_e_t)
    pass_s_r_g, pass_e_r_g = idx_to_ghz(pass_s_r), idx_to_ghz(pass_e_r)
    abs_s_r_g,  abs_e_r_g  = idx_to_ghz(abs_s_r),  idx_to_ghz(abs_e_r)

    img_dir = os.path.join(save_dir, "img")
    os.makedirs(img_dir, exist_ok=True)

    fig = plt.figure(figsize=(10, 9))

    ax1 = plt.subplot(3, 1, 1)
    ax1.set_title(f"Compare epoch {epoch+1}/{epochs}  (idx_real={idx_real})")
    ax1.plot(x_list, gen_S11, label="gen_S11")
    ax1.plot(x_list, real_S11, label="real_S11")
    ax1.set_xlim(2, 16); ax1.set_ylim(0, 1.1)
    ax1.set_ylabel("S11")
    ax1.legend(loc="best")

    ax2 = plt.subplot(3, 1, 2)
    ax2.plot(x_list, gen_S21, label="gen_S21")
    ax2.plot(x_list, real_S21, label="real_S21")
    ax2.axvline(pass_s_t_g, linestyle="--", label="y_target pass_s")
    ax2.axvline(pass_e_t_g, linestyle="--", label="y_target pass_e")
    ax2.axvline(pass_s_r_g, linestyle=":",  label="y_real pass_s")
    ax2.axvline(pass_e_r_g, linestyle=":",  label="y_real pass_e")
    ax2.set_xlim(2, 16); ax2.set_ylim(0, 1.1)
    ax2.set_ylabel("S21")
    ax2.legend(loc="best")

    ax3 = plt.subplot(3, 1, 3)
    ax3.plot(x_list, gen_AR, label="gen_AR")
    ax3.plot(x_list, real_AR, label="real_AR")
    ax3.axvline(abs_s_t_g, linestyle="--", label="y_target abs_s")
    ax3.axvline(abs_e_t_g, linestyle="--", label="y_target abs_e")
    ax3.axvline(abs_s_r_g, linestyle=":",  label="y_real abs_s")
    ax3.axvline(abs_e_r_g, linestyle=":",  label="y_real abs_e")
    ax3.set_xlim(2, 16); ax3.set_ylim(0, 1.1)
    ax3.set_xlabel("Frequency (GHz)")
    ax3.set_ylabel("AR")
    ax3.legend(loc="best")

    fig.tight_layout()
    out_path = os.path.join(img_dir, f"compare_epoch{epoch+1}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ======================
# 7) 主函数
# ======================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5)

    parser.add_argument("--threshold_type", type=str, default="hard", choices=["hard", "soft"])
    parser.add_argument("--kernel_sigma", type=float, default=-1, help="<0 use Silverman-ish")
    parser.add_argument("--kappa", type=float, default=-1.4, help="<0 auto scale from abs(kappa)")
    parser.add_argument("--nonzero_soft_weight_threshold", type=float, default=1e-4)

    parser.add_argument("--lambda_phys", type=float, default=10.0, help="weight for energy conservation loss")
    parser.add_argument("--n_critic", type=int, default=1, help="D updates per G update (BCE GAN)")

    parser.add_argument("--bin_w", type=float, default=2.0)
    parser.add_argument("--r_bins", type=int, default=1)
    parser.add_argument("--max_tries", type=int, default=2)

    parser.add_argument("--log_interval_epoch", type=int, default=10)
    parser.add_argument("--plot_interval_epoch", type=int, default=100)
    parser.add_argument("--save_interval_epoch", type=int, default=1000)

    parser.add_argument("--num_workers", type=int, default=0)  # Windows 建议 0
    parser.add_argument("--cache_data_on_gpu", type=int, default=0, help="1: try cache all spectra on GPU")
    opt = parser.parse_args()
    print(opt)

    # 输出目录
    data_disc = "../sweep_0307/CcGAN_" + opt.threshold_type
    os.makedirs(data_disc, exist_ok=True)
    os.makedirs(os.path.join(data_disc, "img"), exist_ok=True)
    os.makedirs(os.path.join(data_disc, "model"), exist_ok=True)

    # 记录参数
    with open(os.path.join(data_disc, "setting.txt"), "w", encoding="utf-8") as f:
        for k, v in vars(opt).items():
            f.write(f"{k}: {v}\n")

    # 随机种子
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # ======================
    # 载入数据
    # ======================
    data_S11 = np.load("../FSR_dataset0603/FSR_S11_0610.npy")
    data_S21 = np.load("../FSR_dataset0603/FSR_S21_0610.npy")
    data_AR  = np.load("../FSR_dataset0603/FSR_AR_0610.npy")

    obj = np.load("../FSR_dataset0603/FSR_band_labels_from_physics_0112.npy", allow_pickle=True).item()
    keep_idx = obj["keep_idx"].astype(np.int64)
    band_labels = obj["band_labels"].astype(np.float32)  # (N,4)

    data_S11 = data_S11[keep_idx]
    data_S21 = data_S21[keep_idx]
    data_AR  = data_AR[keep_idx]

    train_y4 = fix_batch_y4(band_labels.astype(np.float32), max_idx=MAX_IDX)
    N_all = train_y4.shape[0]
    print("N_all:", N_all)

    # torch tensor (CPU)
    S11_parameter = torch.tensor(data_S11, dtype=torch.float32)
    S21_parameter = torch.tensor(data_S21, dtype=torch.float32)
    AR_parameter  = torch.tensor(data_AR,  dtype=torch.float32)

    # buckets
    buckets = build_buckets(train_y4, bin_w=opt.bin_w)

    # ======================
    # 设备
    # ======================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # 可选 cache 数据到 GPU
    data_cached_on_gpu = False
    if device.type == "cuda" and int(opt.cache_data_on_gpu) == 1:
        try:
            S11_gpu = S11_parameter.to(device, non_blocking=True)
            S21_gpu = S21_parameter.to(device, non_blocking=True)
            AR_gpu  = AR_parameter.to(device, non_blocking=True)
            data_cached_on_gpu = True
            print("[Info] cached S11/S21/AR on GPU.")
        except RuntimeError:
            print("[Warn] cache_data_on_gpu failed. fallback CPU->GPU per batch.")
            data_cached_on_gpu = False

    # DataLoader：只返回 idx（避免你之前 batch/index 混乱）
    index_tensor = torch.arange(N_all, dtype=torch.long)
    dataset = TensorDataset(index_tensor)
    data_loader = DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=opt.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(opt.num_workers > 0),
    )

    # ======================
    # kappa / kernel sigmas
    # ======================
    threshold_type = opt.threshold_type
    nonzero_soft_weight_threshold = opt.nonzero_soft_weight_threshold

    kappa = opt.kappa
    if kappa < 0:
        sigma_or_window = float(np.abs(kappa))
        if threshold_type == "hard":
            kappa = sigma_or_window
        else:
            sigma = max(sigma_or_window, 1e-6)
            kappa = 1.0 / (sigma ** 2)

    kernel_sigma = opt.kernel_sigma
    if kernel_sigma < 0:
        stds = np.std(train_y4, axis=0) + 1e-8
        kernel_sigmas = 0.25 * stds * (N_all ** (-1 / 5))
    else:
        kernel_sigmas = np.array([kernel_sigma] * 4, dtype=np.float32)

    kernel_sigma_1, kernel_sigma_2, kernel_sigma_3, kernel_sigma_4 = kernel_sigmas.tolist()

    if threshold_type == "soft":
        th_soft = -np.log(nonzero_soft_weight_threshold) / kappa
    else:
        th_soft = None

    # ======================
    # 模型/优化器
    # ======================
    G = Generator(out_len=L_OUT).to(device)
    D = Discriminator().to(device)

    optimizer_G = torch.optim.Adam(G.parameters(), lr=opt.lr, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(D.parameters(), lr=opt.lr, betas=(0.5, 0.999))

    print("Generator params:", sum(p.numel() for p in G.parameters()))
    print("Discriminator params:", sum(p.numel() for p in D.parameters()))

    # ======================
    # 日志：追加写
    # ======================
    csv_path = os.path.join(data_disc, "Recoder_epoch_metrics.csv")
    cols = [
        "epoch", "time_elapsed", "D_loss", "G_loss", "G_adv",
        "D_real_sigmoid_mean", "D_fake_sigmoid_mean",
        "fallback_rate", "avg_neighbors_found"
    ]
    if not os.path.exists(csv_path):
        pd.DataFrame(columns=cols).to_csv(csv_path, index=False)

    # ======================
    # 训练
    # ======================
    steps_per_epoch = len(data_loader)
    start_time = time.time()

    for epoch in range(opt.epochs):
        sum_d = sum_g = sum_g_adv = 0.0
        sum_D_real = sum_D_fake = 0.0
        sum_fallback = sum_neigh = 0.0

        for _, (idx_batch,) in enumerate(data_loader):
            B = idx_batch.size(0)
            idx_raw = idx_batch.numpy()  # CPU numpy

            # -------- vicinal：采 y_target，并选 batch_real_index --------
            y_raw = train_y4[idx_raw].astype(np.float32).copy()

            eps = np.zeros((B, 4), dtype=np.float32)
            eps[:, 0] = np.random.normal(0, kernel_sigma_1, B)
            eps[:, 1] = np.random.normal(0, kernel_sigma_2, B)
            eps[:, 2] = np.random.normal(0, kernel_sigma_3, B)
            eps[:, 3] = np.random.normal(0, kernel_sigma_4, B)

            y_target = fix_batch_y4(np.clip(y_raw + eps, 0.0, MAX_IDX), max_idx=MAX_IDX)

            batch_real_index = np.zeros(B, dtype=np.int64)
            fallback_count = 0
            neigh_sum = 0

            for j in range(B):
                t_raw = y_raw[j].copy()
                t = y_target[j].copy()

                found = False
                idx_vic = None

                for _try in range(opt.max_tries):
                    cand = query_candidates(buckets, t, bin_w=opt.bin_w, r_bins=opt.r_bins)

                    if threshold_type == "hard":
                        idx_vic = hard_filter(train_y4, cand, t, kappa)
                    else:
                        idx_vic = soft_filter(train_y4, cand, t, th_soft)

                    if idx_vic is not None and idx_vic.size > 0:
                        found = True
                        break

                    # 失败：再 jitter 一次
                    t = t_raw.copy()
                    t[0] += np.random.normal(0, kernel_sigma_1)
                    t[1] += np.random.normal(0, kernel_sigma_2)
                    t[2] += np.random.normal(0, kernel_sigma_3)
                    t[3] += np.random.normal(0, kernel_sigma_4)
                    t = fix_intervals_and_overlap(np.clip(t, 0.0, MAX_IDX), max_idx=MAX_IDX)

                neigh_sum += (int(idx_vic.size) if (idx_vic is not None and idx_vic.size > 0) else 0)

                if not found:
                    fallback_count += 1
                    y_target[j] = t_raw
                    batch_real_index[j] = idx_raw[j]
                else:
                    batch_real_index[j] = int(np.random.choice(idx_vic))
                    y_target[j] = t.copy()

            fallback_rate_batch = fallback_count / max(B, 1)
            avg_neigh_batch = neigh_sum / max(B, 1)

            # -------- cond tensor --------
            y_target_t = torch.from_numpy(y_target).float().to(device, non_blocking=True)
            ybp = y_target_t[:, :2]
            yab = y_target_t[:, 2:]

            # -------- real spec --------
            idx_real_cpu = torch.from_numpy(batch_real_index).long()
            if data_cached_on_gpu:
                idx_real_d = idx_real_cpu.to(device, non_blocking=True)
                real_S11 = S11_gpu[idx_real_d]
                real_S21 = S21_gpu[idx_real_d]
                real_AR  = AR_gpu[idx_real_d]
            else:
                real_S11 = S11_parameter[idx_real_cpu].to(device, non_blocking=True)
                real_S21 = S21_parameter[idx_real_cpu].to(device, non_blocking=True)
                real_AR  = AR_parameter[idx_real_cpu].to(device, non_blocking=True)

            real_spec = torch.stack([real_S11, real_S21, real_AR], dim=1)  # (B,3,141)

            # -------- weights --------
            if threshold_type == "hard":
                real_weights = torch.ones(B, device=device)
            else:
                batch_real_y4 = torch.from_numpy(train_y4[batch_real_index]).float().to(device, non_blocking=True)
                real_weights = torch.exp(-kappa * torch.sum((batch_real_y4 - y_target_t) ** 2, dim=1))
                real_weights = torch.clamp(real_weights, min=nonzero_soft_weight_threshold)
                real_weights = real_weights / (real_weights.mean().detach() + 1e-12)

            # =========================================================
            # (A) Train D (BCE)
            # =========================================================
            d_loss_last = None
            D_real_mean_last = None
            D_fake_mean_last = None

            for _ in range(opt.n_critic):
                D.train()
                optimizer_D.zero_grad(set_to_none=True)

                noise = torch.randn(B, 14 * 4, device=device)
                fake_spec = G(noise, ybp, yab).detach()  # (B,3,141)

                real_logit = D(real_spec[:, 1:3, :], ybp, yab).view(-1)  # (B,2,141) logs
                fake_logit = D(fake_spec[:, 1:3, :], ybp, yab).view(-1)

                # 用 F.binary_cross_entropy_with_logits（数值稳定，不需要手动 clamp+log）
                loss_real = F.binary_cross_entropy_with_logits(
                    real_logit, torch.ones(B, device=device), reduction="none"
                )
                loss_real = torch.mean(real_weights * loss_real)
                loss_fake = F.binary_cross_entropy_with_logits(
                    fake_logit, torch.zeros(B, device=device), reduction="mean"
                )
                d_loss = loss_real + loss_fake

                d_loss.backward()
                optimizer_D.step()

                d_loss_last = float(d_loss.item())
                D_real_mean_last = float(torch.sigmoid(real_logit).detach().mean().item())
                D_fake_mean_last = float(torch.sigmoid(fake_logit).detach().mean().item())

            # =========================================================
            # (B) Train G = adv + lambda_phys * phys
            # =========================================================
            G.train()
            optimizer_G.zero_grad(set_to_none=True)

            noise = torch.randn(B, 14 * 4, device=device)
            gen_spec = G(noise, ybp, yab)  # (B,3,141)

            gen_logit = D(gen_spec[:, 1:3, :], ybp, yab).view(-1)
            # S11 已由 Generator 根号硬计算（无源能量守恒硬约束），无需 physics loss
            g_loss_adv = F.binary_cross_entropy_with_logits(
                gen_logit, torch.ones(B, device=device), reduction="mean"
            )
            g_loss = g_loss_adv
            g_loss.backward()
            optimizer_G.step()

            # -------- accumulate --------
            sum_d += d_loss_last
            sum_g += float(g_loss.item())
            sum_g_adv += float(g_loss_adv.item())
            sum_D_real += D_real_mean_last
            sum_D_fake += D_fake_mean_last
            sum_fallback += float(fallback_rate_batch)
            sum_neigh += float(avg_neigh_batch)

        # epoch avg
        denom = float(steps_per_epoch)
        d_epoch = sum_d / denom
        g_epoch = sum_g / denom
        g_adv_epoch = sum_g_adv / denom
        D_real_epoch = sum_D_real / denom  # sigmoid(logit) mean
        D_fake_epoch = sum_D_fake / denom
        fallback_epoch = sum_fallback / denom
        neigh_epoch = sum_neigh / denom
        elp_time = time.time() - start_time

        # log
        if (epoch + 1) % opt.log_interval_epoch == 0:
            row = {
                "epoch": epoch + 1,
                "time_elapsed": elp_time,
                "D_loss": d_epoch,
                "G_loss": g_epoch,
                "G_adv": g_adv_epoch,
                "D_real_sigmoid_mean": D_real_epoch,
                "D_fake_sigmoid_mean": D_fake_epoch,
                "fallback_rate": fallback_epoch,
                "avg_neighbors_found": neigh_epoch,
            }
            pd.DataFrame([row], columns=cols).to_csv(csv_path, mode="a", header=False, index=False)

            print(
                f"[Epoch {epoch+1}/{opt.epochs}] Time: {elp_time:.1f}s | "
                f"D={d_epoch:.4e} | G={g_epoch:.4e} (adv={g_adv_epoch:.4e}) | "
                f"Dsig(real)={D_real_epoch:.3f} Dsig(fake)={D_fake_epoch:.3f} | "
                f"fallback={fallback_epoch:.3f} neigh={neigh_epoch:.2f}"
            )

        # save
        if (epoch + 1) % opt.save_interval_epoch == 0:
            torch.save(G.state_dict(), os.path.join(data_disc, f"model/Generator_epoch{epoch+1}.pth"))
            torch.save(D.state_dict(), os.path.join(data_disc, f"model/Discriminator_epoch{epoch+1}.pth"))

        # plot
        if (epoch + 1) % opt.plot_interval_epoch == 0:
            plot_one_compare(
                epoch, opt.epochs, G,
                train_y4, S11_parameter, S21_parameter, AR_parameter,
                threshold_type, kappa, nonzero_soft_weight_threshold,
                np.array([kernel_sigma_1, kernel_sigma_2, kernel_sigma_3, kernel_sigma_4], dtype=np.float32),
                data_disc, device
            )

    print("Training finished in {:.2f} hours.".format((time.time() - start_time) / 3600.0))

    # 保存时间
    with open(os.path.join(data_disc, "time.txt"), "w") as f:
        f.write(str((time.time() - start_time) / 3600.0))


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
