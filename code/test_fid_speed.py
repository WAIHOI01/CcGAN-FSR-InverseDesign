"""
Test script: Execution Time & FID for cGAN / CcGAN_hard / CcGAN_soft at epoch 30k.

FID (Frechet Inception Distance)
---------------------------------
FID = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2 * sqrt(Sigma_r @ Sigma_g))

where:
  mu_r, Sigma_r  = mean & covariance of real features
  mu_g, Sigma_g  = mean & covariance of generated features
  sqrt(M)        = matrix square root of M
  Tr(...)        = trace

Lower FID means the generated distribution is closer to the real distribution.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time, math
import sys
from scipy.linalg import sqrtm

# ---------------------------------------------------------------------------
# Model definitions (from plot_curves_em_0319.py)
# ---------------------------------------------------------------------------
def create_smooth_mask(start_idx, end_idx, length=141, temperature=5.0):
    B = start_idx.size(0)
    device = start_idx.device
    grid = torch.arange(length, device=device, dtype=torch.float32).view(1, length).expand(B, -1)
    mask = torch.sigmoid(temperature * (grid - start_idx)) * torch.sigmoid(temperature * (end_idx - grid))
    return mask


class WCcGAN_Generator(nn.Module):
    """Used by CcGAN_hard and CcGAN_soft."""
    def __init__(self, noise_dim=14 * 4, out_len=141):
        super().__init__()
        self.out_len = int(out_len)
        self.l1_len = 9
        self.base_ch = 256
        self.fc = nn.Linear(noise_dim, self.base_ch * self.l1_len)
        self.up1 = nn.ConvTranspose1d(self.base_ch + 2, 128, 4, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(128)
        self.up2 = nn.ConvTranspose1d(128 + 2, 64, 4, 2, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(64)
        self.up3 = nn.ConvTranspose1d(64 + 2, 32, 4, 2, 1, bias=False)
        self.bn3 = nn.BatchNorm1d(32)
        self.up4 = nn.ConvTranspose1d(32 + 2, 16, 4, 2, 1, bias=False)
        self.bn4 = nn.BatchNorm1d(16)
        self.conv_out = nn.Conv1d(16 + 2, 2, kernel_size=3, padding=1)
        self.act = nn.Sigmoid()

    def forward(self, noise, bandpass, bandabsorb):
        B = noise.size(0)
        mask_pass = create_smooth_mask(bandpass[:, 0:1], bandpass[:, 1:2])
        mask_abs  = create_smooth_mask(bandabsorb[:, 0:1], bandabsorb[:, 1:2])
        mask_141  = torch.stack([mask_pass, mask_abs], dim=1)  # (B, 2, 141)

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
        s21_ar = self.act(self.conv_out(h))[:, :, :self.out_len]  # (B, 2, 141)
        # Hard physical constraint: S11 = sqrt(1 - S21^2 - AR)
        s11 = torch.sqrt(torch.clamp(1.0 - s21_ar[:, 0:1, :]**2 - s21_ar[:, 1:2, :], 0.0, 1.0) + 1e-8)
        return torch.cat([s11, s21_ar], dim=1)  # (B, 3, 141): [S11, S21, AR]


class cGAN_LabelEmbedder(nn.Module):
    def __init__(self, num_indices=141, embed_dim=14):
        super().__init__()
        self.label_emb = nn.Embedding(num_indices, embed_dim)

    def forward(self, bandpass, bandabsorb):
        y = torch.cat([bandpass, bandabsorb], dim=1)
        y = torch.round(y.float()).clamp(0, 140).long()
        return self.label_emb(y).view(y.size(0), -1)


class Baseline_cGAN_Generator(nn.Module):
    """Used by cGAN."""
    def __init__(self, noise_dim=14 * 4, out_len=141, num_indices=141, embed_dim=14):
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
            nn.Conv1d(16, 2, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, noise, bandpass, bandabsorb):
        y_emb = self.label_embedder(bandpass, bandabsorb)
        h = self.fc(torch.cat([noise.float(), y_emb], dim=-1))
        h = h.view(-1, self.base_ch, self.l1_len)
        out = self.block(h)[:, :, :self.out_len]  # (B, 2, 141): [S21, AR]
        return out


# ---------------------------------------------------------------------------
# cDDPM model + DDIM sampler
# ---------------------------------------------------------------------------
T_DIFFUSION = 200

def timestep_embedding(t, dim=128):
    half = dim // 2
    emb = math.log(10000) / (half - 1)
    emb = torch.exp(torch.arange(half, device=t.device).float() * -emb)
    emb = t[:, None].float() * emb[None, :]
    return torch.cat([emb.sin(), emb.cos()], dim=-1)

def make_mask(start_idx, end_idx, length=141, temperature=5.0):
    B, device = start_idx.size(0), start_idx.device
    grid = torch.arange(length, device=device).float().view(1, length).expand(B, -1)
    return torch.sigmoid(temperature * (grid - start_idx)) * torch.sigmoid(temperature * (end_idx - grid))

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
    def __init__(self, model, timesteps=T_DIFFUSION, beta_start=1e-4, beta_end=0.02, device='cpu'):
        self.model = model
        self.timesteps = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1. - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0).to(device)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)

    @torch.no_grad()
    def sample(self, shape, masks, y, ddim_steps=20):
        device = y.device
        x = torch.randn(shape, device=device)
        sqrt_one_minus = torch.sqrt(1. - self.alphas_cumprod)
        times = torch.linspace(self.timesteps - 1, 0, ddim_steps + 1, device=device).long()
        for i in range(ddim_steps):
            t_cur = times[i]
            t_prev = times[i + 1]
            t = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)
            a = self.sqrt_alphas_cumprod[t_cur].view(-1, 1, 1)
            b = sqrt_one_minus[t_cur].view(-1, 1, 1)
            eps = self.model(torch.cat([x, masks], dim=1), t, y)
            x0_pred = (x - b * eps) / a.clamp(min=1e-8)
            x0_pred = x0_pred.clamp(-1.0, 1.0)
            if t_prev < 0:
                return x0_pred
            a_prev = torch.sqrt(self.alphas_cumprod[t_prev].view(-1, 1, 1))
            b_prev = torch.sqrt(1. - self.alphas_cumprod[t_prev].view(-1, 1, 1))
            x = a_prev * x0_pred + b_prev * eps
        return x

# ---------------------------------------------------------------------------
# FID calculation
# ---------------------------------------------------------------------------
def calculate_fid(data_real, data_gen):
    """
    FID = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2 * sqrt(Sigma_r @ Sigma_g))
    """
    data_real = np.asarray(data_real)
    data_gen  = np.asarray(data_gen)

    mu_r = np.mean(data_real, axis=0)
    mu_g = np.mean(data_gen,  axis=0)
    sigma_r = np.cov(data_real, rowvar=False)
    sigma_g = np.cov(data_gen,  rowvar=False)

    diff = mu_r - mu_g
    diff_sq = np.sum(diff ** 2)

    covmean, _ = sqrtm(sigma_r @ sigma_g, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff_sq + np.trace(sigma_r + sigma_g - 2.0 * covmean)
    return fid


# ---------------------------------------------------------------------------
# Generate samples given a generator and labels
# ---------------------------------------------------------------------------
def generate_samples(generator, labels, device, noise_dim=56):
    """Generate S21 & AR samples for given labels, return as (N, 282)."""
    generator.eval()
    n = len(labels)
    batch_size = 500
    results = []

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_labels = labels[start:end]
            bsz = len(batch_labels)

            ybp = torch.tensor(batch_labels[:, :2], dtype=torch.float32, device=device)
            yab = torch.tensor(batch_labels[:, 2:], dtype=torch.float32, device=device)
            noise = torch.randn(bsz, noise_dim, device=device)

            out = generator(noise, ybp, yab)

            if out.shape[1] == 3:
                # CcGAN: (B, 3, 141) → [S11, S21, AR]
                s21 = out[:, 1, :].cpu().numpy()
                ar  = out[:, 2, :].cpu().numpy()
            else:
                # cGAN: (B, 2, 141) → [S21, AR]
                s21 = out[:, 0, :].cpu().numpy()
                ar  = out[:, 1, :].cpu().numpy()

            results.append(np.concatenate([s21, ar], axis=1))

    return np.concatenate(results, axis=0)


def generate_cddpm_samples(sampler, model, labels, device, ddim_steps=20, batch_size=200):
    """Generate S21 & AR via cDDPM DDIM sampling.  Return (N, 282)."""
    model.eval()
    n = len(labels)
    results = []

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_labels = labels[start:end]
            bsz = len(batch_labels)

            y_lab = torch.tensor(batch_labels, dtype=torch.float32, device=device)
            y_norm = y_lab / 140.0
            masks = torch.stack([make_mask(y_lab[:, 0:1], y_lab[:, 1:2]),
                                 make_mask(y_lab[:, 2:3], y_lab[:, 3:4])], dim=1)

            gen = sampler.sample((bsz, 3, 141), masks, y_norm, ddim_steps=ddim_steps)
            gen = (gen * 0.5 + 0.5).clamp(0, 1).cpu().numpy()  # [-1,1] -> [0,1]
            s21 = gen[:, 1, :]
            ar  = gen[:, 2, :]
            results.append(np.concatenate([s21, ar], axis=1))

    return np.concatenate(results, axis=0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    np.random.seed(42)
    torch.manual_seed(42)

    # --- Load real data ---
    print("\n=== Loading real dataset ===")
    real_s21  = np.load("../dataset/FSR_S21_all.npy")     # (14967, 141)
    real_ar   = np.load("../dataset/FSR_AR_all.npy")      # (14967, 141)
    real_labels = np.load("../dataset/FSR_label_all.npy").astype(np.float32)  # (14967, 4)
    real_features = np.concatenate([real_s21, real_ar], axis=1)     # (14967, 282)

    print(f"  Real S21: {real_s21.shape}, Real AR: {real_ar.shape}")
    print(f"  Real features: {real_features.shape}")
    print(f"  Labels: {real_labels.shape}")

    # --- Model configs ---
    models = {
        "cGAN": {
            "class": Baseline_cGAN_Generator,
            "path": "../model/cGAN_baseline/model/Generator_epoch30000.pth",
            "kwargs": {},
            "type": "gan",
        },
        "CcGAN_hard": {
            "class": WCcGAN_Generator,
            "path": "../model/CcGAN_hard/model/Generator_epoch30000.pth",
            "kwargs": {},
            "type": "gan",
        },
        "CcGAN_soft": {
            "class": WCcGAN_Generator,
            "path": "../model/CcGAN_soft/model/Generator_epoch30000.pth",
            "kwargs": {},
            "type": "gan",
        },
        "cDDPM": {
            "class": UNet1D_CDDPM,
            "path": "../model/cDDPM_baseline/model/final.pth",
            "kwargs": {"in_ch": 5, "out_ch": 3, "base_ch": 64},
            "type": "diffusion",
        },
    }

    results = {}

    for name, cfg in models.items():
        print(f"\n=== {name} ===")

        # Build & load
        g = cfg["class"](**cfg["kwargs"]).to(device)
        state = torch.load(cfg["path"], map_location=device, weights_only=True)
        g.load_state_dict(state)
        g.eval()

        is_diffusion = cfg.get("type") == "diffusion"
        if is_diffusion:
            sampler = DDIMSampler(g, device=device)

        # Parameters
        n_params = sum(p.numel() for p in g.parameters())
        print(f"  Parameters: {n_params:,}")

        # --- Execution time: single sample (warmup + average) ---
        ybp = torch.tensor([[100.0, 115.0]], device=device)
        yab = torch.tensor([[20.0, 40.0]],  device=device)

        if is_diffusion:
            y_lab = torch.cat([ybp, yab], dim=1)  # (1, 4)
            y_norm = y_lab / 140.0
            masks = torch.stack([make_mask(y_lab[:, 0:1], y_lab[:, 1:2]),
                                 make_mask(y_lab[:, 2:3], y_lab[:, 3:4])], dim=1)

            for _ in range(5):
                _ = sampler.sample((1, 3, 141), masks, y_norm, ddim_steps=20)

            if device.type == "cuda":
                torch.cuda.synchronize()

            n_runs = 30
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = sampler.sample((1, 3, 141), masks, y_norm, ddim_steps=20)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_single = (time.perf_counter() - t0) / n_runs * 1000  # ms
        else:
            for _ in range(10):
                _ = g(torch.randn(1, 56, device=device), ybp, yab)

            if device.type == "cuda":
                torch.cuda.synchronize()

            n_runs = 200
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = g(torch.randn(1, 56, device=device), ybp, yab)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_single = (time.perf_counter() - t0) / n_runs * 1000  # ms
        print(f"  Single inference: {t_single:.3f} ms")

        # --- Execution time: batch of 500 ---
        if is_diffusion:
            y_lab_500 = torch.tensor(np.tile([[100.0, 115.0, 20.0, 40.0]], (500, 1)),
                                     dtype=torch.float32, device=device)
            y_norm_500 = y_lab_500 / 140.0
            masks_500 = torch.stack([make_mask(y_lab_500[:, 0:1], y_lab_500[:, 1:2]),
                                     make_mask(y_lab_500[:, 2:3], y_lab_500[:, 3:4])], dim=1)

            for _ in range(3):
                _ = sampler.sample((500, 3, 141), masks_500, y_norm_500, ddim_steps=20)

            if device.type == "cuda":
                torch.cuda.synchronize()

            n_runs = 10
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = sampler.sample((500, 3, 141), masks_500, y_norm_500, ddim_steps=20)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_batch = (time.perf_counter() - t0) / n_runs * 1000  # ms
        else:
            ybp_500 = torch.tensor(np.tile([[100.0, 115.0]], (500, 1)), dtype=torch.float32, device=device)
            yab_500 = torch.tensor(np.tile([[20.0, 40.0]], (500, 1)),   dtype=torch.float32, device=device)

            for _ in range(10):
                _ = g(torch.randn(500, 56, device=device), ybp_500, yab_500)

            if device.type == "cuda":
                torch.cuda.synchronize()

            n_runs = 50
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = g(torch.randn(500, 56, device=device), ybp_500, yab_500)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_batch = (time.perf_counter() - t0) / n_runs * 1000  # ms
        print(f"  Batch-500 inference: {t_batch:.3f} ms ({t_batch / 500:.3f} ms/sample)")

        # --- Generate samples for FID ---
        print(f"  Generating {len(real_labels)} samples for FID ...")
        t0 = time.perf_counter()
        if is_diffusion:
            gen_feat = generate_cddpm_samples(sampler, g, real_labels, device)
        else:
            gen_feat = generate_samples(g, real_labels, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gen = time.perf_counter() - t0
        print(f"  Generation time: {t_gen:.2f} s for {len(real_labels)} samples")

        # --- FID ---
        print(f"  Computing FID ...")
        fid = calculate_fid(real_features, gen_feat)
        print(f"  FID = {fid:.4f}")

        results[name] = {
            "params": n_params,
            "t_single_ms": t_single,
            "t_batch_ms": t_batch,
            "fid": fid,
        }

        del g
        if is_diffusion:
            del sampler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --- Summary ---
    print("\n" + "=" * 72)
    print(f"{'Model':<16} {'Params':>10} {'Single(ms)':>12} {'Batch500(ms)':>13} {'FID':>10}")
    print("-" * 72)
    for name, r in results.items():
        print(f"{name:<16} {r['params']:>10,} {r['t_single_ms']:>12.3f} {r['t_batch_ms']:>13.3f} {r['fid']:>10.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
