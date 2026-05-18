# ============================================
# Native cDDPM baseline — 1D U-Net + standard DDPM
# Minimal implementation for comparison with CcGAN.
# ============================================

import os, time, math, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# ======================
# Constants
# ======================
MAX_IDX = 140.0
L_OUT = 141
T = 200  # diffusion steps


# ======================
# Label utils (same as CcGAN)
# ======================
def fix_intervals_and_overlap(y4, max_idx):
    y = np.clip(np.asarray(y4, dtype=np.float32), 0.0, max_idx)
    if y[0] > y[1]: y[0], y[1] = y[1], y[0]
    if y[2] > y[3]: y[2], y[3] = y[3], y[2]
    return np.clip(y, 0.0, max_idx)

def fix_batch_y4(Y, max_idx):
    out = np.zeros_like(Y, dtype=np.float32)
    for i in range(Y.shape[0]):
        out[i] = fix_intervals_and_overlap(Y[i], max_idx)
    return out

def make_mask(start_idx, end_idx, length=L_OUT, temperature=5.0):
    B, device = start_idx.size(0), start_idx.device
    grid = torch.arange(length, device=device).float().view(1, length).expand(B, -1)
    return torch.sigmoid(temperature * (grid - start_idx)) * torch.sigmoid(temperature * (end_idx - grid))


# ======================
# Sinusoidal time embedding
# ======================
def timestep_embedding(t, dim=128):
    half = dim // 2
    emb = math.log(10000) / (half - 1)
    emb = torch.exp(torch.arange(half, device=t.device).float() * -emb)
    emb = t[:, None].float() * emb[None, :]
    return torch.cat([emb.sin(), emb.cos()], dim=-1)


# ======================
# 1D U-Net
# ======================
class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, temb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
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


class UNet1D(nn.Module):
    def __init__(self, in_ch=5, out_ch=3, base_ch=64, ch_mults=(1, 2, 4), temb_dim=256):
        super().__init__()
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
                "res": ResBlock1D(enc_in[i], chs[i], temb_dim),
                "down": nn.Conv1d(chs[i], chs[i], 3, stride=2, padding=1) if not is_last else nn.Identity(),
            }))

        mid_ch = chs[-1]
        self.mid1 = ResBlock1D(mid_ch, mid_ch, temb_dim)
        self.mid2 = ResBlock1D(mid_ch, mid_ch, temb_dim)

        self.ups = nn.ModuleList()
        skip_chs = chs[-2::-1] + [base_ch]
        prev_ch = mid_ch
        for i in range(len(chs)):
            dec_out = skip_chs[i + 1] if i < len(chs) - 1 else base_ch
            self.ups.append(nn.ModuleDict({
                "up": nn.ConvTranspose1d(prev_ch, prev_ch, 4, stride=2, padding=1) if i > 0 else nn.Identity(),
                "res": ResBlock1D(prev_ch + skip_chs[i], dec_out, temb_dim),
            }))
            prev_ch = dec_out

        self.out_conv = nn.Sequential(nn.GroupNorm(8, base_ch), nn.SiLU(),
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


# ======================
# DDPM Scheduler
# ======================
class DDPMScheduler:
    def __init__(self, timesteps=200, beta_start=1e-4, beta_end=0.02, device='cpu'):
        self.timesteps = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        for name, val in [
            ('betas', betas), ('alphas', alphas),
            ('alphas_cumprod', alphas_cumprod),
            ('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod)),
            ('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod)),
            ('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)),
            ('posterior_mean_coef2', (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod)),
            ('posterior_variance', betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)),
        ]:
            setattr(self, name, val.to(device))

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        a = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        b = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return a * x0 + b * noise

    @torch.no_grad()
    def p_sample(self, model, x, t, masks, y):
        a = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        b = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        eps = model(torch.cat([x, masks], dim=1), t, y)
        x0_pred = (x - b * eps) / a.clamp(min=1e-8)
        x0_pred = x0_pred.clamp(-1.0, 1.0)
        c1 = self.posterior_mean_coef1[t].view(-1, 1, 1)
        c2 = self.posterior_mean_coef2[t].view(-1, 1, 1)
        mean = c1 * x0_pred + c2 * x
        if (t == 0).any():
            return mean
        noise = torch.randn_like(x)
        return mean + torch.sqrt(self.posterior_variance[t].view(-1, 1, 1)) * noise

    @torch.no_grad()
    def sample(self, model, shape, masks, y, device):
        x = torch.randn(shape, device=device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t, masks, y)
        return x


# ======================
# Plotting
# ======================
@torch.no_grad()
def plot_sample(epoch, epochs, model, sched, train_y4, S11_t, S21_t, AR_t, save_dir, device):
    model.eval()
    N = train_y4.shape[0]

    idx = np.random.randint(0, N)
    y_tgt = train_y4[idx].astype(np.float32)
    idx_r = int(np.argmin(np.sum((train_y4 - y_tgt[None, :]) ** 2, axis=1)))

    y_t = torch.from_numpy(y_tgt).float().to(device).view(1, 4)
    y_n = y_t / MAX_IDX
    masks = torch.stack([make_mask(y_t[:, 0:1], y_t[:, 1:2]),
                         make_mask(y_t[:, 2:3], y_t[:, 3:4])], dim=1)

    gen = sched.sample(model, (1, 3, L_OUT), masks, y_n, device)
    gen = (gen * 0.5 + 0.5).clamp(0, 1)[0].cpu().numpy()

    real_S11 = S11_t[idx_r].cpu().numpy() * 0.5 + 0.5
    real_S21 = S21_t[idx_r].cpu().numpy() * 0.5 + 0.5
    real_AR = AR_t[idx_r].cpu().numpy() * 0.5 + 0.5

    xl = np.linspace(2, 16, L_OUT)
    ghz = lambda v: v * 0.1 + 2.0

    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    for ax, g, r, lbl in zip(axes, gen, [real_S11, real_S21, real_AR], ['S11', 'S21', 'AR']):
        ax.plot(xl, g, label=f'gen_{lbl}')
        ax.plot(xl, r, label=f'real_{lbl}')
        ax.set_xlim(2, 16); ax.set_ylim(0, 1.1); ax.set_ylabel(lbl); ax.legend()

    axes[1].axvline(ghz(y_tgt[0]), ls='--'); axes[1].axvline(ghz(y_tgt[1]), ls='--')
    axes[2].axvline(ghz(y_tgt[2]), ls='--'); axes[2].axvline(ghz(y_tgt[3]), ls='--')

    fig.suptitle(f"cDDPM epoch {epoch+1}/{epochs}")
    fig.tight_layout()
    os.makedirs(os.path.join(save_dir, "img"), exist_ok=True)
    fig.savefig(os.path.join(save_dir, "img", f"epoch{epoch+1}.png"), dpi=150)
    plt.close(fig)
    model.train()


# ======================
# Main
# ======================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base_ch", type=int, default=64)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--plot_interval", type=int, default=200)
    parser.add_argument("--save_interval", type=int, default=500)
    opt = parser.parse_args()
    print(opt)

    save_dir = "../model/cDDPM_baseline"
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, "model"), exist_ok=True)

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # -------- Load data --------
    S11 = np.load("../dataset/FSR_S11_all.npy")
    S21 = np.load("../dataset/FSR_S21_all.npy")
    AR = np.load("../dataset/FSR_AR_all.npy")
    band_labels = np.load("../dataset/FSR_label_all.npy").astype(np.float32)

    S11, S21, AR = S11, S21, np.clip(AR, 0, 1)
    labels = fix_batch_y4(band_labels, MAX_IDX)
    N = labels.shape[0]
    print(f"N: {N}")

    # Scale to [-1, 1]
    S11_t = torch.tensor(S11 * 2 - 1, dtype=torch.float32)
    S21_t = torch.tensor(S21 * 2 - 1, dtype=torch.float32)
    AR_t = torch.tensor(AR * 2 - 1, dtype=torch.float32)

    loader = DataLoader(TensorDataset(torch.arange(N, dtype=torch.long)),
                        batch_size=opt.batch_size, shuffle=True, drop_last=True)

    # -------- Model --------
    model = UNet1D(in_ch=5, out_ch=3, base_ch=opt.base_ch).to(device)
    scheduler = DDPMScheduler(timesteps=T, device=device)
    optm = torch.optim.Adam(model.parameters(), lr=opt.lr)

    print(f"UNet params: {sum(p.numel() for p in model.parameters()):,}")

    # -------- Train --------
    t0 = time.time()
    for epoch in range(opt.epochs):
        total_loss = 0.0
        for (idx_batch,) in loader:
            B = idx_batch.size(0)
            idx = idx_batch.numpy()

            x0 = torch.stack([S11_t[idx_batch], S21_t[idx_batch], AR_t[idx_batch]], dim=1).to(device)
            y_lab = torch.from_numpy(labels[idx]).float().to(device)
            y_norm = y_lab / MAX_IDX

            masks = torch.stack([
                make_mask(y_lab[:, 0:1], y_lab[:, 1:2]),
                make_mask(y_lab[:, 2:3], y_lab[:, 3:4]),
            ], dim=1)

            t = torch.randint(0, T, (B,), device=device).long()
            noise = torch.randn_like(x0)
            xt = scheduler.q_sample(x0, t, noise)
            pred = model(torch.cat([xt, masks], dim=1), t, y_norm)
            loss = F.mse_loss(pred, noise)

            optm.zero_grad()
            loss.backward()
            optm.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if (epoch + 1) % opt.log_interval == 0:
            elp = time.time() - t0
            print(f"[{epoch+1}/{opt.epochs}] {elp:.0f}s | loss={avg_loss:.6f}")
            pd.DataFrame([{"epoch": epoch+1, "time": elp, "loss": avg_loss}]).to_csv(
                os.path.join(save_dir, "log.csv"), mode="a", header=not os.path.exists(os.path.join(save_dir, "log.csv")), index=False)

        if (epoch + 1) % opt.save_interval == 0:
            torch.save(model.state_dict(), os.path.join(save_dir, f"model/epoch{epoch+1}.pth"))

        if (epoch + 1) % opt.plot_interval == 0:
            plot_sample(epoch, opt.epochs, model, scheduler, labels, S11_t, S21_t, AR_t, save_dir, device)

    torch.save(model.state_dict(), os.path.join(save_dir, "model/final.pth"))
    print(f"Done in {(time.time()-t0)/3600:.2f}h")


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
