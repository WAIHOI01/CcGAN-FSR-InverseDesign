"""Load the four generators plus the inverse/forward networks, and run them.

Three things this module exists to get right:

1. ``Baseline_cGAN_Generator`` emits a *flat 282-vector* (S21 then AR) and never
   produces S11. ``WCcGAN_Generator`` emits ``(3, 141)`` = S11, S21, AR.
2. cDDPM samples in [-1, 1]; everything else is already in [0, 1].
3. ``ForwardResNetMLP`` takes *scaled* parameters and returns the 423-d curve.
"""

import json
import os
import sys

import numpy as np
import torch

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)
CODE_DIR = os.path.join(PROJECT_ROOT, "code")

if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import plot_heatmap as ph  # noqa: E402  (defines the generator classes)

from labels import MAX_IDX, PARAM_KEYS  # noqa: E402

MODEL_IDS = ["cgan", "ccgan_hard", "ccgan_soft", "cddpm"]
CURVE_DIM = 423
NOISE_DIM = 14 * 4
DDIM_STEPS = 20

_MODEL_SPECS = {
    "cgan": {
        "cls": "Baseline_cGAN_Generator",
        "weights": "model/cGAN_baseline/Generator_epoch30000.pth",
    },
    "ccgan_hard": {
        "cls": "WCcGAN_Generator",
        "weights": "sweep_0307/CcGAN_hard/model/Generator_epoch10000.pth",
    },
    "ccgan_soft": {
        "cls": "WCcGAN_Generator",
        "weights": "sweep_0307/CcGAN_soft/model/Generator_epoch10000.pth",
    },
}
_CDDPM_WEIGHTS = "sweep_0513/cDDPM_baseline/model/final.pth"
_CDDPM_BASE_CH = 64
_INVERSE_PATH = (
    "v3_inverse_multibranch_resnet_FSR/model/inverse_multibranch_resnet_best_v3.pth"
)
_FORWARD_PATH = "v3_forward_resnetmlp_FSR/model/forward_resnetmlp_best_v3.pth"
_SCALER_JSON = os.path.join(DEMO_DIR, "scaler_v3.json")


class Engine:
    """Holds every loaded network plus the scaler coefficients."""

    def __init__(self, device, generators, sampler, inverse, forward, scaler):
        self.device = device
        self.generators = generators
        self.sampler = sampler
        self.inverse = inverse
        self.forward = forward
        # de-normalisation map: physical = scaled * scale + offset.  The offset
        # is data_min (NOT sklearn's negative ``min_``), matching scaler_v3.json.
        self.scale = np.asarray(scaler["scale"], dtype=np.float32)
        self.offset = np.asarray(scaler["data_min"], dtype=np.float32)
        self.data_min = np.asarray(scaler["data_min"], dtype=np.float32)
        self.data_max = np.asarray(scaler["data_max"], dtype=np.float32)
        self.params = list(scaler["params"])
        # One noise vector shared by every GAN cell, mirroring plot_heatmap.py
        gen = torch.Generator(device="cpu").manual_seed(20260910)
        self.fixed_noise = torch.randn(1, NOISE_DIM, generator=gen).to(device)


def _require(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing model asset: {path}")
    return path


def load_engine(model_ids=None, device=None):
    model_ids = list(model_ids) if model_ids else list(MODEL_IDS)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    with open(_SCALER_JSON, "r", encoding="utf-8") as fh:
        scaler = json.load(fh)
    if list(scaler["params"]) != PARAM_KEYS:
        raise ValueError(f"scaler params {scaler['params']} != {PARAM_KEYS}")

    generators = {}
    for model_id in model_ids:
        if model_id == "cddpm":
            continue
        spec = _MODEL_SPECS[model_id]
        net = getattr(ph, spec["cls"])().to(device)
        weights = _require(os.path.join(PROJECT_ROOT, spec["weights"]))
        net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        net.eval()
        generators[model_id] = net

    sampler = None
    if "cddpm" in model_ids:
        cddpm = ph.UNet1D_CDDPM(in_ch=5, out_ch=3, base_ch=_CDDPM_BASE_CH).to(device)
        weights = _require(os.path.join(PROJECT_ROOT, _CDDPM_WEIGHTS))
        ckpt = torch.load(weights, map_location=device, weights_only=True)
        cddpm.load_state_dict(ckpt if "model" not in ckpt else ckpt["model"])
        cddpm.eval()
        sampler = ph.DDIMSampler(cddpm, device=device)

    # The inverse/forward classes live in code/models.py, not plot_heatmap.py.
    # Note the class name: ForwardResNetMLP, *not* ResNetMLP.
    import models as models_mod

    inverse = models_mod.InverseMultiBranchResNet(
        input_size=CURVE_DIM, output_size=len(PARAM_KEYS)
    ).to(device)
    inverse.load_state_dict(
        torch.load(_require(os.path.join(PROJECT_ROOT, _INVERSE_PATH)),
                   map_location=device, weights_only=True)
    )
    inverse.eval()

    forward = models_mod.ForwardResNetMLP(
        input_size=len(PARAM_KEYS), output_size=CURVE_DIM
    ).to(device)
    forward.load_state_dict(
        torch.load(_require(os.path.join(PROJECT_ROOT, _FORWARD_PATH)),
                   map_location=device, weights_only=True)
    )
    forward.eval()

    return Engine(device, generators, sampler, inverse, forward, scaler)


@torch.no_grad()
def generate_curves(engine, model_id, labels, fixed_noise=None, seed=None):
    """labels: (N, 4) float32 in frequency-index units -> float32 (N, 3, 141)."""
    labels = np.atleast_2d(np.asarray(labels, dtype=np.float32))
    lab = torch.tensor(labels, dtype=torch.float32, device=engine.device)
    ybp, yab = lab[:, 0:2], lab[:, 2:4]
    n = labels.shape[0]

    if model_id == "cddpm":
        if seed is not None:
            torch.manual_seed(seed)
        shape = (n, 3, ph.FREQ_LEN)
        masks = torch.stack(
            [
                ph.make_mask_cddpm(ybp[:, 0:1], ybp[:, 1:2]),
                ph.make_mask_cddpm(yab[:, 0:1], yab[:, 1:2]),
            ],
            dim=1,
        )
        y_norm = lab / MAX_IDX
        out = engine.sampler.sample(
            shape, masks, y_norm, engine.device, ddim_steps=DDIM_STEPS
        )
        # DDIM works in [-1, 1]; map back to the [0, 1] convention
        return (out * 0.5 + 0.5).clamp(0, 1).cpu().numpy().astype(np.float32)

    net = engine.generators[model_id]
    noise = fixed_noise if fixed_noise is not None else engine.fixed_noise
    noise = noise.expand(n, -1)
    out = net(noise, ybp, yab).cpu().numpy()

    if model_id == "cgan":
        # Flat (N, 282): channel 0 = S21, channel 1 = AR. No S11 head, so recover
        # it from the energy identity the CcGAN generator bakes in:
        #     s11 = sqrt(1 - s21^2 - ar)
        flat = out.reshape(n, 2, ph.FREQ_LEN)
        s21, ar = flat[:, 0, :], flat[:, 1, :]
        s11 = np.sqrt(np.clip(1.0 - s21**2 - ar, 0.0, 1.0) + 1e-8)
    else:
        # (N, 3, 141) = S11, S21, AR
        s11, s21, ar = out[:, 0, :], out[:, 1, :], out[:, 2, :]

    return np.stack([s11, s21, ar], axis=1).astype(np.float32)


def generate_curve(engine, model_id, label, fixed_noise=None, seed=None):
    return generate_curves(engine, model_id, np.asarray(label)[None, :],
                           fixed_noise=fixed_noise, seed=seed)[0]


@torch.no_grad()
def predict_params(engine, curves):
    """curves: (N, 423) or (N, 3, 141) float in [0,1] -> float32 (N, 7) physical."""
    arr = np.asarray(curves, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 3:
        arr = arr.reshape(arr.shape[0], -1)
    elif arr.ndim == 2 and arr.shape == (3, ph.FREQ_LEN):
        # a single channeled curve (3, 141) -> (1, 423)
        arr = arr.reshape(1, -1)
    if arr.shape[1] != CURVE_DIM:
        raise ValueError(f"expected {CURVE_DIM} curve values, got {arr.shape[1]}")

    x = torch.tensor(arr, dtype=torch.float32, device=engine.device)
    scaled = engine.inverse(x).cpu().numpy()
    return (scaled * engine.scale + engine.offset).astype(np.float32)


@torch.no_grad()
def forward_curves(engine, params):
    """params: (N, 7) *physical* values -> float32 (N, 423) predicted curve."""
    arr = np.atleast_2d(np.asarray(params, dtype=np.float32))
    scaled = (arr - engine.offset) / engine.scale          # inverse of predict_params
    x = torch.tensor(scaled, dtype=torch.float32, device=engine.device)
    return engine.forward(x).cpu().numpy().astype(np.float32)
