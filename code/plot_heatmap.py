"""
Recovery Heatmap Generator
===========================
Generates publication-quality heatmaps for band recovery analysis.
1. Exponential-decay nonlinear normalization for enhanced contrast.
2. Exports all coordinates' Raw & Norm recovery values to CSV.
3. Plots 2-3 hide colorbar for LaTeX 1xN panel layout.

Usage:
  # Full scan (takes ~1.5 hours with default settings):
  python code/plot_heatmap.py \\
      --cgan_path ../model/cGAN_baseline/model/Generator_epoch30000.pth \\
      --ccgan_hard_path ../model/CcGAN_hard/model/Generator_epoch30000.pth \\
      --ccgan_soft_path ../model/CcGAN_soft/model/Generator_epoch30000.pth \\
      --cddpm_path ../model/cDDPM_baseline/model/final.pth \\
      --out_dir ../figs_paper_recovery_heatmap

  # Skip scan (reload cached results for fast replotting):
  python code/plot_heatmap.py \\
      --cgan_path ../model/cGAN_baseline/model/Generator_epoch30000.pth \\
      --ccgan_hard_path ../model/CcGAN_hard/model/Generator_epoch30000.pth \\
      --ccgan_soft_path ../model/CcGAN_soft/model/Generator_epoch30000.pth \\
      --cddpm_path ../model/cDDPM_baseline/model/final.pth \\
      --out_dir ../figs_paper_recovery_heatmap --skip_scan
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable
import os, math
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# ==== 1. 顶刊排版字体设置 ====
plt.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 11,
    'mathtext.fontset': 'stix',
    'axes.linewidth': 1.0,
})

FREQ_LEN = 141

# ─────────────────────────────────────────────
# 2. 网络定义 (保持核心架构一致)
# ─────────────────────────────────────────────
def create_smooth_mask(start_idx, end_idx, length=141, temperature=5.0):
    B = start_idx.size(0)
    device = start_idx.device
    grid = torch.arange(length, device=device, dtype=torch.float32).view(1, length).expand(B, -1)
    mask = torch.sigmoid(temperature * (grid - start_idx)) * torch.sigmoid(temperature * (end_idx - grid))
    return mask

class WCcGAN_Generator(nn.Module):
    def __init__(self, noise_dim=14 * 4, out_len=141):
        super().__init__()
        self.out_len = int(out_len)
        self.l1_len = 9
        self.base_ch = 256
        self.fc = nn.Linear(noise_dim, self.base_ch * self.l1_len)
        self.up1 = nn.ConvTranspose1d(self.base_ch + 2, 128, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(128)
        self.up2 = nn.ConvTranspose1d(128 + 2, 64, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(64)
        self.up3 = nn.ConvTranspose1d(64 + 2, 32, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm1d(32)
        self.up4 = nn.ConvTranspose1d(32 + 2, 16, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn4 = nn.BatchNorm1d(16)
        self.conv_out = nn.Conv1d(16 + 2, 2, kernel_size=3, padding=1)
        self.act = nn.Sigmoid()

    def forward(self, noise, bandpass, bandabsorb):
        B = noise.size(0)
        mask_pass = create_smooth_mask(bandpass[:, 0:1], bandpass[:, 1:2])
        mask_abs  = create_smooth_mask(bandabsorb[:, 0:1], bandabsorb[:, 1:2])
        mask_141  = torch.stack([mask_pass, mask_abs], dim=1)

        m9  = F.adaptive_avg_pool1d(mask_141, 9)
        m18 = F.adaptive_avg_pool1d(mask_141, 18)
        m36 = F.adaptive_avg_pool1d(mask_141, 36)
        m72 = F.adaptive_avg_pool1d(mask_141, 72)

        h = self.fc(noise).view(B, self.base_ch, self.l1_len)
        h = torch.cat([h, m9], dim=1);  h = F.leaky_relu(self.bn1(self.up1(h)), 0.2, inplace=True)
        h = torch.cat([h, m18], dim=1); h = F.leaky_relu(self.bn2(self.up2(h)), 0.2, inplace=True)
        h = torch.cat([h, m36], dim=1); h = F.leaky_relu(self.bn3(self.up3(h)), 0.2, inplace=True)
        h = torch.cat([h, m72], dim=1); h = F.leaky_relu(self.bn4(self.up4(h)), 0.2, inplace=True)

        m144 = F.adaptive_avg_pool1d(mask_141, h.size(2))
        h = torch.cat([h, m144], dim=1)
        s21_ar = self.act(self.conv_out(h))[:, :, :self.out_len]
        s11 = torch.sqrt(torch.clamp(1.0 - s21_ar[:, 0:1, :]**2 - s21_ar[:, 1:2, :], 0.0, 1.0) + 1e-8)
        return torch.cat([s11, s21_ar], dim=1)

class cGAN_LabelEmbedder(nn.Module):
    def __init__(self, num_indices=141, embed_dim=14):
        super().__init__()
        self.label_emb = nn.Embedding(num_indices, embed_dim)
    def forward(self, bandpass, bandabsorb):
        y = torch.cat([bandpass, bandabsorb], dim=1)
        y = torch.round(y.float()).clamp(0, 140).long()
        return self.label_emb(y).view(y.size(0), -1)

class Baseline_cGAN_Generator(nn.Module):
    def __init__(self, noise_dim=14*4, out_len=141, num_indices=141, embed_dim=14):
        super().__init__()
        self.out_len = out_len
        self.label_embedder = cGAN_LabelEmbedder(num_indices, embed_dim)
        cond_dim = 4 * embed_dim
        self.l1_len  = 9
        self.base_ch = 256
        self.fc = nn.Linear(noise_dim + cond_dim, self.base_ch * self.l1_len)
        self.block = nn.Sequential(
            nn.ConvTranspose1d(self.base_ch, 128, 4, 2, 1, bias=False), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(128,  64,  4, 2, 1, bias=False), nn.BatchNorm1d(64),  nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(64,   32,  4, 2, 1, bias=False), nn.BatchNorm1d(32),  nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(32,   16,  4, 2, 1, bias=False), nn.BatchNorm1d(16),  nn.LeakyReLU(0.2),
            nn.Conv1d(16, 2, 3, padding=1), nn.Sigmoid()
        )
    def forward(self, noise, bandpass, bandabsorb):
        y_emb = self.label_embedder(bandpass, bandabsorb)
        h = self.fc(torch.cat([noise.float(), y_emb], dim=-1))
        h = h.view(-1, self.base_ch, self.l1_len)
        out = self.block(h)[:, :, :self.out_len]
        return out.reshape(out.size(0), -1)

def build_generator(model_type: str, device):
    if model_type.lower() == "cgan":
        return Baseline_cGAN_Generator().to(device)
    else:
        return WCcGAN_Generator().to(device)

# ─────────────────────────────────────────────
# 2b. cDDPM model + DDIM sampler (for fast evaluation)
# ─────────────────────────────────────────────
L_OUT = 141
MAX_IDX = 140.0
T_DIFFUSION = 200

def timestep_embedding(t, dim=128):
    half = dim // 2
    emb = math.log(10000) / (half - 1)
    emb = torch.exp(torch.arange(half, device=t.device).float() * -emb)
    emb = t[:, None].float() * emb[None, :]
    return torch.cat([emb.sin(), emb.cos()], dim=-1)

class ResBlock1D_CDDPM(nn.Module):
    def __init__(self, in_ch, out_ch, temb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.temb_proj = nn.Linear(temb_dim, out_ch)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = h + self.temb_proj(F.silu(temb))[:, :, None]
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        return h + self.skip(x)

class UNet1D_CDDPM(nn.Module):
    def __init__(self, in_ch=5, out_ch=3, base_ch=64, ch_mults=(1, 2, 4)):
        super().__init__()
        temb_dim = 256
        self.temb_mlp = nn.Sequential(
            nn.Linear(128, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
        self.label_mlp = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, temb_dim))

        chs = [base_ch * m for m in ch_mults]
        self.init_conv = nn.Conv1d(in_ch, base_ch, 3, padding=1)

        self.downs = nn.ModuleList()
        enc_in = [base_ch] + chs[:-1]
        for i in range(len(chs)):
            is_last = (i == len(chs) - 1)
            self.downs.append(nn.ModuleDict({
                "res": ResBlock1D_CDDPM(enc_in[i], chs[i], temb_dim),
                "down": nn.Conv1d(chs[i], chs[i], 3, stride=2, padding=1) if not is_last else nn.Identity(),
            }))

        mid_ch = chs[-1]
        self.mid1 = ResBlock1D_CDDPM(mid_ch, mid_ch, temb_dim)
        self.mid2 = ResBlock1D_CDDPM(mid_ch, mid_ch, temb_dim)

        self.ups = nn.ModuleList()
        skip_chs = chs[-2::-1] + [base_ch]
        prev_ch = mid_ch
        for i in range(len(chs)):
            dec_out = skip_chs[i + 1] if i < len(chs) - 1 else base_ch
            self.ups.append(nn.ModuleDict({
                "up": nn.ConvTranspose1d(prev_ch, prev_ch, 4, stride=2, padding=1) if i > 0 else nn.Identity(),
                "res": ResBlock1D_CDDPM(prev_ch + skip_chs[i], dec_out, temb_dim),
            }))
            prev_ch = dec_out

        self.out_conv = nn.Sequential(nn.GroupNorm(min(8, base_ch), base_ch), nn.SiLU(),
                                       nn.Conv1d(base_ch, out_ch, 3, padding=1))

    def forward(self, x, t, y):
        temb = self.temb_mlp(timestep_embedding(t)) + self.label_mlp(y)
        h = self.init_conv(x)
        skips = []
        for block in self.downs:
            skips.append(h)
            h = block["res"](h, temb)
            h = block["down"](h)
        h = self.mid1(h, temb)
        h = self.mid2(h, temb)
        for i, block in enumerate(self.ups):
            if i > 0:
                h = block["up"](h)
            skip = skips[len(self.downs) - 1 - i]
            if h.shape[-1] > skip.shape[-1]: h = h[..., :skip.shape[-1]]
            elif h.shape[-1] < skip.shape[-1]: h = F.pad(h, (0, skip.shape[-1] - h.shape[-1]))
            h = torch.cat([h, skip], dim=1)
            h = block["res"](h, temb)
        return self.out_conv(h)

class DDIMSampler:
    """DDIM sampler for fast evaluation (~20 steps). Works on any DDPM-trained model."""
    def __init__(self, model, timesteps=T_DIFFUSION, beta_start=1e-4, beta_end=0.02, device='cpu'):
        self.model = model
        self.timesteps = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1. - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0).to(device)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)

    @torch.no_grad()
    def sample(self, shape, masks, y, device, ddim_steps=20, eta=0.0):
        x = torch.randn(shape, device=device)
        times = torch.linspace(self.timesteps - 1, 0, ddim_steps + 1, device=device).long()
        for i in range(ddim_steps):
            t_cur = times[i]
            t_prev = times[i + 1]
            t = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)
            a = self.sqrt_alphas_cumprod[t_cur].view(-1, 1, 1)
            b = self.sqrt_one_minus_alphas_cumprod[t_cur].view(-1, 1, 1)
            eps = self.model(torch.cat([x, masks], dim=1), t, y)
            x0_pred = (x - b * eps) / a.clamp(min=1e-8)
            x0_pred = x0_pred.clamp(-1.0, 1.0)
            if t_prev < 0:
                return x0_pred
            a_prev = self.sqrt_alphas_cumprod[t_prev].view(-1, 1, 1)
            b_prev = torch.sqrt(1. - self.alphas_cumprod[t_prev].view(-1, 1, 1))
            sigma = eta * torch.sqrt((1. - self.alphas_cumprod[t_prev]) / (1. - self.alphas_cumprod[t_cur] + 1e-8)) * \
                    torch.sqrt(1. - self.alphas_cumprod[t_cur] / self.alphas_cumprod[t_prev].clamp(min=1e-8))
            pred_dir = b_prev * eps
            x = a_prev * x0_pred + pred_dir
            if eta > 0:
                x = x + sigma * torch.randn_like(x)
        return x

def make_mask_cddpm(start_idx, end_idx, length=141, temperature=5.0):
    B, device = start_idx.size(0), start_idx.device
    grid = torch.arange(length, device=device).float().view(1, length).expand(B, -1)
    return torch.sigmoid(temperature * (grid - start_idx)) * torch.sigmoid(temperature * (end_idx - grid))

# ─────────────────────────────────────────────
# 3. 核心计算工具
# ─────────────────────────────────────────────
def load_real_dataset_labels(filepath='../dataset/FSR_label_all.npy'):
    try:
        labels = np.load(filepath).astype(int)
        return labels
    except Exception as e:
        print(f"[Warning] Failed to load dataset labels: {e}")
        return None

def calculate_band_recovery_raw(f_l1, f_l2, curve, threshold, smooth_k=3):
    kernel = np.ones(smooth_k) / smooth_k
    curve_s = np.convolve(curve, kernel, mode='same')
    half = smooth_k // 2
    if half > 0:
        curve_s[:half] = curve[:half]
        curve_s[-half:] = curve[-half:]
        
    start_list, stop_list, bw_list = [], [], []
    flag = 0
    for i in range(len(curve_s)):
        if curve_s[i] >= threshold and flag == 0:
            si = i - 1 if (i > 0 and abs(curve_s[i-1]-threshold) < abs(curve_s[i]-threshold)) else i
            start_list.append(si)
            flag = 1
        elif curve_s[i] <= threshold and flag == 1:
            ei = i - 1 if abs(curve_s[i-1]-threshold) < abs(curve_s[i]-threshold) else i
            stop_list.append(ei)
            flag = 0
    if flag == 1: stop_list.append(len(curve_s) - 1)
    
    if len(start_list) == 0:
        start_idx = stop_idx = int(np.argmax(curve_s))
    else:
        for j in range(len(start_list)):
            bw_list.append(stop_list[j] - start_list[j])
        best = bw_list.index(max(bw_list))
        start_idx, stop_idx = start_list[best], stop_list[best]
        
    raw_error = -(abs(start_idx - f_l1) + abs(stop_idx - f_l2))
    return raw_error

# ─────────────────────────────────────────────
# 4. 独立且统一尺寸的绘图函数
# ─────────────────────────────────────────────
def save_standalone_heatmap(data_matrix, cmap, vmin, vmax, out_name, cbar_label, show_cbar=True):
    """
    保存完全独立、无标题的热力图。
    通过控制 show_cbar，使得主矩阵图的物理比例（Aspect Ratio）始终完全一致，
    便于后续在 LaTeX 中直接对其进行高度组合拼接。
    """
    fig, ax = plt.subplots(figsize=(3.4, 3.0)) 
    
    im = ax.imshow(data_matrix, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)

    tick_locs = np.arange(0, 141, 20)
    tick_labels = [f"{(l * 0.1 + 2.0):.1f}" for l in tick_locs]
    ax.set_xticks(tick_locs)
    ax.set_xticklabels(tick_labels, rotation=30)
    ax.set_yticks(tick_locs)
    ax.set_yticklabels(tick_labels)

    ax.set_xlabel("Passband Center (GHz)")
    ax.set_ylabel("Absorption Center (GHz)")

    # 为了确保有/无 Colorbar 两种情况主图大小始终对齐：
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    
    if show_cbar:
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label(cbar_label, fontsize=10)
    else:
        # 如果不需要 Colorbar，直接把预留的空间切除，这样 tight_layout 裁剪后会更窄，
        # 但主图矩阵依然是一个正方形！在 LaTeX 里以 height 为基准对其即可完美缩放。
        cax.remove()

    plt.savefig(out_name + ".pdf", bbox_inches='tight', dpi=600)
    plt.savefig(out_name + ".png", bbox_inches='tight', dpi=600)
    plt.close()

# ─────────────────────────────────────────────
# 5. 主程序
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cgan_path", type=str, required=True, help="Baseline cGAN pth")
    parser.add_argument("--ccgan_hard_path", type=str, required=True, help="CcGAN Hard pth")
    parser.add_argument("--ccgan_soft_path", type=str, required=True, help="CcGAN Soft pth")
    parser.add_argument("--cddpm_path", type=str, default="", help="cDDPM pth (optional)")
    parser.add_argument("--ddim_steps", type=int, default=20, help="cDDPM DDIM sampling steps")
    parser.add_argument("--out_dir", type=str, default="../figs_paper_recovery_heatmap", help="Output directory for heatmaps and CSV")
    parser.add_argument("--num_bw_samples", type=int, default=5, help="动态带宽的三等分采样数")
    parser.add_argument("--decay_factor", type=float, default=40.0,
                        help="指数衰减系数，决定对比度敏感度，数值越小对比越惨烈")
    parser.add_argument("--skip_scan", action="store_true", default=False,
                        help="跳过网格扫描，直接加载缓存结果（用于快速重绘）")
    opt = parser.parse_args()

    os.makedirs(opt.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 载入模型
    models = {
        'cGAN': build_generator('cgan', device),
        'CcGAN-Hard': build_generator('ccgan', device),
        'CcGAN-Soft': build_generator('ccgan', device)
    }
    models['cGAN'].load_state_dict(torch.load(opt.cgan_path, map_location=device, weights_only=True))
    models['CcGAN-Hard'].load_state_dict(torch.load(opt.ccgan_hard_path, map_location=device, weights_only=True))
    models['CcGAN-Soft'].load_state_dict(torch.load(opt.ccgan_soft_path, map_location=device, weights_only=True))

    # cDDPM (optional)
    cddpm_sampler = None
    if opt.cddpm_path:
        cddpm_model = UNet1D_CDDPM(in_ch=5, out_ch=3, base_ch=64).to(device)
        ckpt = torch.load(opt.cddpm_path, map_location=device, weights_only=True)
        cddpm_model.load_state_dict(ckpt if 'model' not in ckpt else ckpt['model'])
        cddpm_model.eval()
        cddpm_sampler = DDIMSampler(cddpm_model, device=device)
        models['cDDPM'] = cddpm_model  # placeholder, actual sampling via cddpm_sampler
        print(f"[cDDPM] Loaded, {opt.ddim_steps} DDIM steps")

    for net in models.values(): net.eval()

    # 1. 计算数据集密度矩阵
    real_labels = load_real_dataset_labels()
    density_map = np.zeros((FREQ_LEN, FREQ_LEN))
    if real_labels is not None:
        for lbl in real_labels:
            pc, ac = int((lbl[0]+lbl[1])/2), int((lbl[2]+lbl[3])/2)
            if 0 <= pc < FREQ_LEN and 0 <= ac < FREQ_LEN:
                density_map[ac, pc] += 1
                
    log_density_map = np.log1p(density_map)

    # 2. 遍历频率矩阵，基于动态带宽搜集原始误差
    raw_maps = {m: np.full((FREQ_LEN, FREQ_LEN), np.nan) for m in models.keys()}
    cache_path = os.path.join(opt.out_dir, "grid_scan_cache.npz")

    if opt.skip_scan and os.path.exists(cache_path):
        print("[SkipScan] Loading cached grid scan results...")
        cached = np.load(cache_path, allow_pickle=True)
        for m_name in models.keys():
            key = f"raw_{m_name}"
            if key in cached:
                raw_maps[m_name] = cached[key]
        print(f"[SkipScan] Loaded {len(models)} raw maps from cache.")
    else:
        print("\n[Start] Scanning Frequency Grid with Dynamic Bandwidth...")

        noise = torch.randn(1, 14*4, device=device)
        MIN_BW_IDX = 1

        for idx_pc in tqdm(range(FREQ_LEN)):
            for idx_ac in range(FREQ_LEN):
                dist = abs(idx_pc - idx_ac)
                max_bw = dist
                if max_bw < MIN_BW_IDX: continue

                bw_candidates = np.unique(np.linspace(MIN_BW_IDX, max_bw, opt.num_bw_samples).astype(int))
                err_sums = {m: 0.0 for m in models.keys()}
                valid_counts = {m: 0 for m in models.keys()}

                for bw in bw_candidates:
                    ps = max(0, idx_pc - bw // 2)
                    pe = min(FREQ_LEN - 1, idx_pc + bw // 2)
                    as_ = max(0, idx_ac - bw // 2)
                    ae = min(FREQ_LEN - 1, idx_ac + bw // 2)

                    if pe - ps < 2 or ae - as_ < 2: continue
                    if pe >= as_ and idx_pc < idx_ac: continue
                    if ae >= ps and idx_ac < idx_pc: continue

                    ybp = torch.tensor([[ps, pe]], dtype=torch.float32, device=device)
                    yab = torch.tensor([[as_, ae]], dtype=torch.float32, device=device)

                    with torch.no_grad():
                        for m_name, net in models.items():
                            if m_name == 'cDDPM':
                                y_norm = torch.tensor([[ps, pe, as_, ae]], dtype=torch.float32, device=device) / MAX_IDX
                                masks = torch.stack([make_mask_cddpm(ybp[:, 0:1], ybp[:, 1:2]),
                                                     make_mask_cddpm(yab[:, 0:1], yab[:, 1:2])], dim=1)
                                gen_out = cddpm_sampler.sample((1, 3, FREQ_LEN), masks, y_norm, device, ddim_steps=opt.ddim_steps)
                                gen_out = (gen_out * 0.5 + 0.5).clamp(0, 1)[0].cpu().numpy()
                                S21_g = gen_out[1, :]
                                AR_g  = gen_out[2, :]
                            else:
                                gen_out = net(noise, ybp, yab).cpu().numpy()[0]
                                if m_name == 'cGAN':
                                    S21_g = gen_out[:FREQ_LEN]
                                    AR_g  = gen_out[FREQ_LEN:2*FREQ_LEN]
                                else:
                                    S21_g = gen_out[1, :]
                                    AR_g  = gen_out[2, :]

                            err_pass = calculate_band_recovery_raw(ps, pe, S21_g, 0.9)
                            err_abs  = calculate_band_recovery_raw(as_, ae, AR_g, 0.8)

                            err_sums[m_name] += (err_pass + err_abs) / 2.0
                            valid_counts[m_name] += 1

                for m_name in models.keys():
                    if valid_counts[m_name] > 0:
                        raw_maps[m_name][idx_ac, idx_pc] = err_sums[m_name] / valid_counts[m_name]

        # Save cache for future fast reload
        save_dict = {f"raw_{k}": v for k, v in raw_maps.items()}
        np.savez_compressed(cache_path, **save_dict)
        print(f"[Cache] Grid scan saved to {cache_path}")

    # 3. 指数衰减非线性归一化
    print(f"\n[Info] Applying Exponential Decay Normalization (tau = {opt.decay_factor})...")
    norm_maps = {}
    for m_name in models.keys():
        norm_maps[m_name] = np.exp(raw_maps[m_name] / opt.decay_factor)

    # 4. 导出所有数据至 CSV 文件
    print("\n[Start] Exporting results to CSV...")
    csv_data = []
    for idx_pc in range(FREQ_LEN):
        for idx_ac in range(FREQ_LEN):
            if not np.isnan(raw_maps['cGAN'][idx_ac, idx_pc]):
                row = {
                    'Pass_Center_GHz': idx_pc * 0.1 + 2.0,
                    'Abs_Center_GHz': idx_ac * 0.1 + 2.0,
                    'Dataset_Density': density_map[idx_ac, idx_pc],
                    'RawErr_cGAN': raw_maps['cGAN'][idx_ac, idx_pc],
                    'RawErr_CcGAN_Hard': raw_maps['CcGAN-Hard'][idx_ac, idx_pc],
                    'RawErr_CcGAN_Soft': raw_maps['CcGAN-Soft'][idx_ac, idx_pc],
                    'NormScore_cGAN': norm_maps['cGAN'][idx_ac, idx_pc],
                    'NormScore_CcGAN_Hard': norm_maps['CcGAN-Hard'][idx_ac, idx_pc],
                    'NormScore_CcGAN_Soft': norm_maps['CcGAN-Soft'][idx_ac, idx_pc],
                }
                if 'cDDPM' in raw_maps:
                    row['RawErr_cDDPM'] = raw_maps['cDDPM'][idx_ac, idx_pc]
                    row['NormScore_cDDPM'] = norm_maps['cDDPM'][idx_ac, idx_pc]
                csv_data.append(row)
                
    df = pd.DataFrame(csv_data)
    csv_path = os.path.join(opt.out_dir, "heatmap_recovery_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Done] CSV saved to {csv_path}")

    # 5. 生成 4 张独立的完美对齐的热力图 (【控制 Colorbar 显示】)
    print("\n[Start] Plotting 4 Independent Heatmaps...")
    
    cmap_den = plt.cm.coolwarm.copy()
    cmap_rec = plt.cm.coolwarm.copy()
    cmap_rec.set_bad(color="#FFFFFF") # 无效区填浅灰

    # (1) 密度图 -> 保留 Colorbar
    save_standalone_heatmap(
        log_density_map, cmap_den, 
        vmin=0, vmax=np.nanmax(log_density_map), 
        out_name=os.path.join(opt.out_dir, "fig_heatmap_1_density"),
        cbar_label="Log-Scaled Sample Density",
        show_cbar=True
    )

    # (2) cGAN -> 隐藏 Colorbar，省出宽度
    save_standalone_heatmap(
        norm_maps['cGAN'], cmap_rec, 
        vmin=0.0, vmax=1.0, 
        out_name=os.path.join(opt.out_dir, "fig_heatmap_2_cgan"),
        cbar_label="",
        show_cbar=False
    )

    # (3) CcGAN Hard -> 隐藏 Colorbar，省出宽度
    save_standalone_heatmap(
        norm_maps['CcGAN-Hard'], cmap_rec, 
        vmin=0.0, vmax=1.0, 
        out_name=os.path.join(opt.out_dir, "fig_heatmap_3_ccgan_hard"),
        cbar_label="",
        show_cbar=False
    )

    # (4) CcGAN Soft -> 保留 Colorbar
    save_standalone_heatmap(
        norm_maps['CcGAN-Soft'], cmap_rec,
        vmin=0.0, vmax=1.0,
        out_name=os.path.join(opt.out_dir, "fig_heatmap_4_ccgan_soft"),
        cbar_label="Recovery Score",
        show_cbar=True
    )

    # (5) cDDPM -> 保留 Colorbar
    if 'cDDPM' in norm_maps:
        save_standalone_heatmap(
            norm_maps['cDDPM'], cmap_rec,
            vmin=0.0, vmax=1.0,
            out_name=os.path.join(opt.out_dir, "fig_heatmap_5_cddpm"),
            cbar_label="Recovery Score",
            show_cbar=True
        )

    print("[Success] All figures and CSV exported perfectly!")

if __name__ == "__main__":
    main()