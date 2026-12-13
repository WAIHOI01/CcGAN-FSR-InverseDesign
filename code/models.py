"""Model architectures for CcGAN-FSR inverse design.

Consolidates all model definitions previously spread across:
  fsr_tandem_models_0402.py, inverse_tandem_compare_common.py,
  inverse_tandem_compare_common_v2.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PARAM_KEYS = [
    "d",    # paper d
    "diff_r", # paper d_r1
    "gap_sq", # paper gap
    "r_sq",  # paper r_s
    "r_sq_sm", # paper r_q
    "t_sublayer", # paper h_2
    "w_sq_sm", # paper w_q
]
FREQ_GRID = np.linspace(2.0, 16.0, 141, dtype=np.float32)
NUM_FREQ = len(FREQ_GRID)
CURVE_CHANNELS = 3
CURVE_DIM = CURVE_CHANNELS * NUM_FREQ


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------
def _mlp(in_dim, hidden_dim, out_dim, num_hidden=2):
    layers = [nn.Linear(in_dim, hidden_dim), nn.GELU()]
    for _ in range(num_hidden - 1):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class ResidualMLPBlock(nn.Module):
    def __init__(self, hidden_size, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


# ---------------------------------------------------------------------------
# Forward models  (param -> curve)
# ---------------------------------------------------------------------------
class ForwardDeepONet(nn.Module):
    def __init__(
        self,
        param_dim=len(PARAM_KEYS),
        hidden_size=256,
        latent_dim=256,
        num_fourier=64,
        fourier_scale=3.0,
        fusion_hidden=128,
        freq_grid=None,
    ):
        super().__init__()
        if freq_grid is None:
            freq_grid = FREQ_GRID
        freq_tensor = torch.tensor(freq_grid, dtype=torch.float32).view(-1, 1)
        self.register_buffer("freq_grid", freq_tensor)

        low_freq = torch.randn(1, num_fourier // 2, dtype=torch.float32) * 1.0
        high_freq = torch.randn(1, num_fourier - num_fourier // 2, dtype=torch.float32) * max(fourier_scale, 1.0)
        self.register_buffer("fourier_B", torch.cat([low_freq, high_freq], dim=1))

        trunk_input_dim = num_fourier * 2
        self.channels = ("s11", "s21", "ar")
        self.branch_heads = nn.ModuleDict({
            name: _mlp(param_dim, hidden_size, latent_dim, num_hidden=3) for name in self.channels
        })
        self.trunk_heads = nn.ModuleDict({
            name: _mlp(trunk_input_dim, hidden_size, latent_dim, num_hidden=2) for name in self.channels
        })
        self.fuse_heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(latent_dim, fusion_hidden), nn.GELU(), nn.Linear(fusion_hidden, 1))
            for name in self.channels
        })
        self.bias_heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(param_dim, 64), nn.GELU(), nn.Linear(64, len(freq_grid)))
            for name in self.channels
        })
        self.refine_heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.LayerNorm(len(freq_grid)),
                nn.Linear(len(freq_grid), len(freq_grid)),
                nn.GELU(),
                nn.Linear(len(freq_grid), len(freq_grid)),
            )
            for name in self.channels
        })

    def fourier_encode(self, x):
        projection = 2.0 * np.pi * (x @ self.fourier_B)
        return torch.cat([torch.sin(projection), torch.cos(projection)], dim=-1)

    def forward(self, params_scaled):
        encoded_freq = self.fourier_encode(self.freq_grid)
        outputs = []
        for name in self.channels:
            branch = self.branch_heads[name](params_scaled)
            trunk = self.trunk_heads[name](encoded_freq)
            interact = branch.unsqueeze(1) * trunk.unsqueeze(0)
            pred = self.fuse_heads[name](interact).squeeze(-1) + self.bias_heads[name](params_scaled)
            pred = pred + self.refine_heads[name](pred)
            outputs.append(pred)
        return torch.cat(outputs, dim=1)


class ForwardResNetMLP(nn.Module):
    def __init__(self, input_size=len(PARAM_KEYS), hidden_size=512, output_size=CURVE_DIM,
                 num_blocks=4, dropout=0.05):
        super().__init__()
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
            )
            for _ in range(num_blocks)
        ])
        self.head = nn.Sequential(nn.GELU(), nn.Linear(hidden_size, output_size))

    def forward(self, x):
        h = self.input_proj(x)
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


def build_forward_model(arch):
    if arch == "deeponet":
        return ForwardDeepONet(param_dim=len(PARAM_KEYS), freq_grid=FREQ_GRID)
    if arch == "resnetmlp":
        return ForwardResNetMLP(input_size=len(PARAM_KEYS), output_size=CURVE_DIM)
    raise ValueError(f"Unsupported forward arch: {arch}")


# ---------------------------------------------------------------------------
# Inverse models  (curve -> param)
# ---------------------------------------------------------------------------
class InverseMLP(nn.Module):
    def __init__(self, input_size=CURVE_DIM, hidden_size=256, output_size=len(PARAM_KEYS)):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        return self.model(x)


class InverseMultiBranchResNet(nn.Module):
    def __init__(
        self,
        input_size,
        num_freq=NUM_FREQ,
        output_size=len(PARAM_KEYS),
        branch_hidden=128,
        fusion_hidden=256,
        num_res_blocks=4,
        dropout=0.1,
        output_activation="sigmoid",
    ):
        super().__init__()
        if input_size % num_freq != 0:
            raise ValueError(f"input_size={input_size} is not divisible by num_freq={num_freq}")
        self.num_freq = int(num_freq)
        self.num_branches = int(input_size // num_freq)
        if self.num_branches not in (2, 3):
            raise ValueError(f"Expected 2 or 3 branches, got {self.num_branches}")

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.num_freq, branch_hidden),
                nn.LayerNorm(branch_hidden),
                nn.GELU(),
                nn.Linear(branch_hidden, branch_hidden),
                nn.GELU(),
            )
            for _ in range(self.num_branches)
        ])
        self.fusion_proj = nn.Sequential(
            nn.Linear(branch_hidden * self.num_branches, fusion_hidden),
            nn.LayerNorm(fusion_hidden),
            nn.GELU(),
        )
        self.res_blocks = nn.ModuleList([
            ResidualMLPBlock(fusion_hidden, dropout=dropout) for _ in range(num_res_blocks)
        ])
        head_layers = [
            nn.Linear(fusion_hidden, fusion_hidden // 2),
            nn.GELU(),
            nn.Linear(fusion_hidden // 2, output_size),
        ]
        # Section 5 of the paper uses a linear-output inverse model so that it
        # can extrapolate beyond the training ranges.  Fig. 7's v3 model keeps
        # the Sigmoid, which bounds the output to the scaler's [0, 1] range.
        if output_activation == "sigmoid":
            head_layers.append(nn.Sigmoid())
        elif output_activation != "linear":
            raise ValueError(f"Unsupported output_activation: {output_activation}")
        self.head = nn.Sequential(*head_layers)

    def forward(self, x):
        features = []
        for branch_idx, branch in enumerate(self.branches):
            start = branch_idx * self.num_freq
            end = (branch_idx + 1) * self.num_freq
            features.append(branch(x[:, start:end]))
        h = self.fusion_proj(torch.cat(features, dim=-1))
        for block in self.res_blocks:
            h = block(h)
        return self.head(h)


def build_inverse_model(arch, input_size, dropout=0.1, output_activation="sigmoid"):
    if arch == "mlp":
        # The 0330 tandem MLP is linear by design (Section 5); the flag is
        # irrelevant here because InverseMLP has no output activation.
        return InverseMLP(input_size=input_size, hidden_size=256, output_size=len(PARAM_KEYS))
    if arch == "multibranch_resnet":
        return InverseMultiBranchResNet(
            input_size=input_size,
            output_size=len(PARAM_KEYS),
            branch_hidden=128,
            fusion_hidden=256,
            num_res_blocks=4,
            dropout=dropout,
            output_activation=output_activation,
        )
    raise ValueError(f"Unsupported inverse arch: {arch}")


# ---------------------------------------------------------------------------
# Tandem wrapper
# ---------------------------------------------------------------------------
class TandemNet(nn.Module):
    def __init__(self, inverse_model, forward_model):
        super().__init__()
        self.inverse_model = inverse_model
        self.forward_model = forward_model

    def forward(self, inverse_curves):
        pred_params_scaled = self.inverse_model(inverse_curves)
        recon_curves = self.forward_model(pred_params_scaled)
        return pred_params_scaled, recon_curves


# ---------------------------------------------------------------------------
# Physics loss
# ---------------------------------------------------------------------------
def split_curve_components(curve):
    s11 = curve[:, :NUM_FREQ]
    s21 = curve[:, NUM_FREQ:2 * NUM_FREQ]
    ar = curve[:, 2 * NUM_FREQ:]
    return s11, s21, ar


def physics_loss(pred_curve):
    s11, s21, ar = split_curve_components(pred_curve)
    range_loss = (
        torch.mean(F.relu(-s11) + F.relu(s11 - 1.0))
        + torch.mean(F.relu(-s21) + F.relu(s21 - 1.0))
        + torch.mean(F.relu(-ar) + F.relu(ar - 1.0))
    )
    conservation_loss = torch.mean((s11 ** 2 + s21 ** 2 + ar - 1.0) ** 2)
    return range_loss + conservation_loss
