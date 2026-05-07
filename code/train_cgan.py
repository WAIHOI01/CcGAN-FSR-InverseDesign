import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch import Tensor, LongTensor
import argparse
import os
import time
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

# ============================================
# Baseline cGAN for FSR (S11 / S21 / AR)
# Use normal cGAN training behavior (no vicinal target smoothing, no physics loss)
# BUT use a Conv1D / ConvTranspose1D architecture for comparison. 
# Added time logging. 
# ============================================

MAX_IDX = 140.0
L_OUT = 141

# ======================
# 1. 载入数据
# ======================
def load_data():
    data_S11 = np.load('../FSR_dataset0603/FSR_S11_0610.npy')
    data_S21 = np.load('../FSR_dataset0603/FSR_S21_0610.npy')
    data_AR  = np.load('../FSR_dataset0603/FSR_AR_0610.npy')
    
    obj = np.load('../FSR_dataset0603/FSR_band_labels_from_physics_0112.npy', allow_pickle=True).item()
    keep_idx    = obj["keep_idx"].astype(np.int64)
    band_labels = obj["band_labels"].astype(np.float32)

    data_S11 = data_S11[keep_idx]
    data_S21 = data_S21[keep_idx]
    data_AR  = data_AR[keep_idx]
    
    return data_S11, data_S21, data_AR, band_labels

# ======================
# 模型定义
# ======================
class LabelEmbedder(nn.Module):
    def __init__(self, num_indices=141, embed_dim=14):
        super().__init__()
        self.label_emb = nn.Embedding(num_indices, embed_dim)

    def forward(self, bandpass, bandabsorb):
        y = torch.cat([bandpass, bandabsorb], dim=1)
        y = torch.round(y.float()).clamp(0, 140).long()
        e = self.label_emb(y)
        return e.view(y.size(0), -1)

class Generator(nn.Module):
    def __init__(self, noise_dim=14*4, out_len=141, num_indices=141, embed_dim=14):
        super().__init__()
        self.out_len = out_len
        self.label_embedder = LabelEmbedder(num_indices, embed_dim)
        
        cond_dim = 4 * embed_dim 
        self.l1_len = 9
        self.base_ch = 256
        
        self.fc = nn.Linear(noise_dim + cond_dim, self.base_ch * self.l1_len)
        
        self.block = nn.Sequential(
            nn.ConvTranspose1d(self.base_ch, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(16, 2, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, noise, bandpass, bandabsorb):
        y_emb = self.label_embedder(bandpass, bandabsorb)
        h = torch.cat([noise.float(), y_emb], dim=-1)
        h = self.fc(h)
        h = h.view(-1, self.base_ch, self.l1_len)
        out = self.block(h)
        out = out[:, :, :self.out_len] 
        return out.reshape(out.size(0), -1)

class Discriminator(nn.Module):
    def __init__(self, out_len=141, num_indices=141, embed_dim=14):
        super().__init__()
        self.out_len = out_len
        self.label_embedder = LabelEmbedder(num_indices, embed_dim)
        
        cond_dim = 4 * embed_dim 
        in_channels = 2 + cond_dim
        
        from torch.nn.utils import spectral_norm
        
        self.block = nn.Sequential(
            spectral_norm(nn.Conv1d(in_channels, 64, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv1d(128, 256, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv1d(256, 512, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = nn.Sequential(
            spectral_norm(nn.Linear(512 * 8, 1)),
            nn.Sigmoid()
        )
        
    def forward(self, S_para, AR_para, bandpass, bandabsorb):
        x = torch.stack([S_para, AR_para], dim=1) 
        y_emb = self.label_embedder(bandpass, bandabsorb) 
        y_map = y_emb.unsqueeze(-1).expand(-1, -1, self.out_len) 
        
        h = torch.cat([x, y_map], dim=1) 
        feat = self.block(h)
        feat = feat.view(feat.size(0), -1)
        return self.fc(feat)

def split_G_out(g_out: torch.Tensor, L=L_OUT):
    S21 = g_out[:, :L]
    AR  = g_out[:, L:2*L]
    return S21, AR

def plot_one_compare_cgan(
    epoch, epochs, G,
    S11_parameter, S21_parameter, AR_parameter,
    bandpass_parameter, bandabsorb_parameter,
    save_dir, device
):
    G.eval()
    N_all = S21_parameter.shape[0]

    idx = np.random.randint(0, N_all)
    real_S11 = S11_parameter[idx].detach().cpu().numpy()
    real_S21 = S21_parameter[idx].detach().cpu().numpy()
    real_AR  = AR_parameter[idx].detach().cpu().numpy()

    ybp = bandpass_parameter[idx].to(device).view(1, 2)
    yab = bandabsorb_parameter[idx].to(device).view(1, 2)

    noise = torch.randn(1, 14 * 4, device=device)
    with torch.no_grad():
        g_out = G(noise, ybp, yab)
        gen_S21_t, gen_AR_t = split_G_out(g_out, L=L_OUT)

    gen_S21 = gen_S21_t.detach().cpu().numpy()[0]
    gen_AR  = gen_AR_t.detach().cpu().numpy()[0]
    gen_S11 = np.sqrt(np.clip(1.0 - gen_S21**2 - gen_AR, a_min=0.0, a_max=None))

    def idx_to_ghz(v):
        return float(v) * 0.1 + 2.0

    pass_s = float(ybp[0, 0].item()); pass_e = float(ybp[0, 1].item())
    abs_s  = float(yab[0, 0].item()); abs_e  = float(yab[0, 1].item())

    pass_s_g, pass_e_g = idx_to_ghz(pass_s), idx_to_ghz(pass_e)
    abs_s_g,  abs_e_g  = idx_to_ghz(abs_s),  idx_to_ghz(abs_e)

    x_list = np.linspace(2, 16, L_OUT)
    img_dir = os.path.join(save_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    fig = plt.figure(figsize=(10, 9))

    ax1 = plt.subplot(3, 1, 1)
    ax1.set_title(f"Conv cGAN Compare epoch {epoch+1}/{epochs} (idx={idx})")
    ax1.plot(x_list, gen_S11, label="gen_S11(from S21/AR)")
    ax1.plot(x_list, real_S11, label="real_S11")
    ax1.set_xlim(2, 16); ax1.set_ylim(0, 1.1)
    ax1.legend(loc="best")

    ax2 = plt.subplot(3, 1, 2)
    ax2.plot(x_list, gen_S21, label="gen_S21")
    ax2.plot(x_list, real_S21, label="real_S21")
    ax2.axvline(pass_s_g, linestyle="--", label="cond pass_s")
    ax2.axvline(pass_e_g, linestyle="--", label="cond pass_e")
    ax2.set_xlim(2, 16); ax2.set_ylim(0, 1.1)
    ax2.legend(loc="best")

    ax3 = plt.subplot(3, 1, 3)
    ax3.plot(x_list, gen_AR, label="gen_AR")
    ax3.plot(x_list, real_AR, label="real_AR")
    ax3.axvline(abs_s_g, linestyle="--", label="cond abs_s")
    ax3.axvline(abs_e_g, linestyle="--", label="cond abs_e")
    ax3.set_xlim(2, 16); ax3.set_ylim(0, 1.1)
    ax3.legend(loc="best")

    fig.tight_layout()
    out_path = os.path.join(img_dir, f"compare_epoch{epoch+1}_num{epochs}_cgan_conv.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--log_interval_epoch", type=int, default=10)
    parser.add_argument("--plot_interval_epoch", type=int, default=100)
    parser.add_argument("--save_interval_epoch", type=int, default=1000)
    parser.add_argument("--data_disc", type=str, default="../sweep_0306/cGAN_conv_baseline")
    
    parser.add_argument("--num_workers", type=int, default=0)
    opt, _ = parser.parse_known_args()

    data_disc = opt.data_disc
    os.makedirs(data_disc, exist_ok=True)
    os.makedirs(os.path.join(data_disc, "img"), exist_ok=True)
    os.makedirs(os.path.join(data_disc, "model"), exist_ok=True)

    with open(os.path.join(data_disc, "setting.txt"), "w") as f:
        for k, v in vars(opt).items():
            f.write(f"{k}: {v}\n")

    torch.manual_seed(42)
    np.random.seed(42)

    data_S11, data_S21, data_AR, band_labels = load_data()
    N_all = data_S11.shape[0]

    S11_parameter = Tensor(data_S11)
    S21_parameter = Tensor(data_S21)
    AR_parameter  = Tensor(data_AR)
    bandpass_parameter   = LongTensor(band_labels[:, :2])
    bandabsorb_parameter = LongTensor(band_labels[:, 2:])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    index_tensor = torch.arange(N_all, dtype=torch.long)
    DataSet = TensorDataset(
        index_tensor,
        S11_parameter, S21_parameter, AR_parameter,
        bandpass_parameter, bandabsorb_parameter
    )
    data_loader = DataLoader(
        DataSet, batch_size=opt.batch_size,
        shuffle=True, drop_last=True, num_workers=opt.num_workers
    )

    G = Generator().to(device)
    D = Discriminator().to(device)

    optimizer_G = torch.optim.Adam(G.parameters(), lr=opt.lr, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(D.parameters(), lr=opt.lr, betas=(0.5, 0.999))

    csv_path = os.path.join(data_disc, "Recoder_epoch_metrics.csv")
    cols = ["epoch", "time_elapsed", "D_loss", "G_loss", "G_adv", "D_real_mean", "D_fake_mean"]
    if not os.path.exists(csv_path):
        pd.DataFrame(columns=cols).to_csv(csv_path, index=False)

    start_time = time.time()
    steps_per_epoch = len(data_loader)

    for epoch in range(opt.epochs):
        sum_d = sum_g = sum_g_adv = sum_D_real = sum_D_fake = 0.0

        for batch, (idx_batch, S11_batch, S21_batch, AR_batch,
                    bandpass_batch, bandabsorb_batch) in enumerate(data_loader):

            B = idx_batch.size(0)
            real_S21 = S21_batch.to(device)
            real_AR  = AR_batch.to(device)
            ybp      = bandpass_batch.to(device)
            yab      = bandabsorb_batch.to(device)

            D.train()
            optimizer_D.zero_grad()

            noise = torch.randn(B, 14*4, device=device)
            g_out_fake = G(noise, ybp, yab).detach()
            fake_S21, fake_AR = split_G_out(g_out_fake)

            real_pred = D(real_S21, real_AR, ybp, yab)
            fake_pred = D(fake_S21, fake_AR, ybp, yab)

            real_pred_c = torch.clamp(real_pred.view(-1), 1e-6, 1-1e-6)
            fake_pred_c = torch.clamp(fake_pred.view(-1), 1e-6, 1-1e-6)

            d_loss = -torch.mean(torch.log(real_pred_c)) - torch.mean(torch.log(1.0 - fake_pred_c))
            d_loss.backward()
            optimizer_D.step()

            D_real_mean_batch = real_pred.detach().mean().item()
            D_fake_mean_batch = fake_pred.detach().mean().item()

            G.train()
            optimizer_G.zero_grad()

            noise = torch.randn(B, 14*4, device=device)
            g_out = G(noise, ybp, yab)
            S21_gen, AR_gen = split_G_out(g_out)

            dis_out = D(S21_gen, AR_gen, ybp, yab)
            dis_out_c = torch.clamp(dis_out.view(-1), 1e-6, 1-1e-6)
            g_loss_adv = -torch.mean(torch.log(dis_out_c))

            g_loss = g_loss_adv
            g_loss.backward()
            optimizer_G.step()

            sum_d += d_loss.item()
            sum_g += g_loss.item()
            sum_g_adv += g_loss_adv.item()
            sum_D_real += D_real_mean_batch
            sum_D_fake += D_fake_mean_batch

        d_epoch = sum_d / steps_per_epoch
        g_epoch = sum_g / steps_per_epoch
        g_adv_epoch = sum_g_adv / steps_per_epoch
        D_real_epoch = sum_D_real / steps_per_epoch
        D_fake_epoch = sum_D_fake / steps_per_epoch
        elp_time = time.time() - start_time

        if (epoch + 1) % opt.log_interval_epoch == 0:
            pd.DataFrame([{
                "epoch": epoch + 1, "time_elapsed": elp_time,
                "D_loss": d_epoch, "G_loss": g_epoch, "G_adv": g_adv_epoch,
                "D_real_mean": D_real_epoch, "D_fake_mean": D_fake_epoch
            }]).to_csv(csv_path, mode="a", header=False, index=False)

            print(
                f"[Epoch {epoch+1}/{opt.epochs}] Time: {elp_time:.1f}s | "
                f"D={d_epoch:.4e} G={g_epoch:.4e} (adv={g_adv_epoch:.4e}) | "
                f"D(real)={D_real_epoch:.3f} D(fake)={D_fake_epoch:.3f}"
            )

        if (epoch + 1) % opt.save_interval_epoch == 0:
            torch.save(G.state_dict(), os.path.join(data_disc, f"model/Generator_epoch{epoch+1}.pth"))
            torch.save(D.state_dict(), os.path.join(data_disc, f"model/Discriminator_epoch{epoch+1}.pth"))

        if (epoch + 1) % opt.plot_interval_epoch == 0:
            plot_one_compare_cgan(
                epoch, opt.epochs, G,
                S11_parameter, S21_parameter, AR_parameter,
                bandpass_parameter, bandabsorb_parameter,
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
