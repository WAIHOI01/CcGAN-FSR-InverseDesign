"""One-off: export the MinMaxScaler affine coefficients to JSON.

Runtime code (precompute.py) must NOT import sklearn: the pickle was written by
sklearn 1.5.1 and this environment runs 1.7.2, which triggers
InconsistentVersionWarning. ``MinMaxScaler(feature_range=(0, 1))`` de-normalises
with a plain affine map, so two 7-vectors are all we need:

    physical = scaled * scale + min_          # == scaler.inverse_transform

``scale``/``min_`` below are the coefficients of *that* map, i.e. they are NOT
raw copies of sklearn's ``scaler.scale_``/``scaler.min_`` -- the forward
``transform`` is ``x * scaler.scale_ + scaler.min_`` and is the other direction.
For ``feature_range=(0, 1)`` the de-normalisation coefficients are exactly
``1 / scaler.scale_`` and ``scaler.data_min_``.
"""

import json
import os

import joblib

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)

PKL_PATH = os.path.join(
    PROJECT_ROOT, "v3_inverse_multibranch_resnet_FSR", "model", "param_scaler_v3.pkl"
)
OUT_PATH = os.path.join(DEMO_DIR, "scaler_v3.json")

PARAM_KEYS = ["d", "diff_r", "gap_sq", "r_sq", "r_sq_sm", "t_sublayer", "w_sq_sm"]


def main():
    scaler = joblib.load(PKL_PATH)
    data_min = [float(v) for v in scaler.data_min_]
    data_max = [float(v) for v in scaler.data_max_]
    # De-normalisation coefficients: scaled -> physical.
    scale = [float(1.0 / v) for v in scaler.scale_]
    offset = [float(v) for v in scaler.data_min_]

    payload = {
        "suffix": "v3",
        "source": "v3_inverse_multibranch_resnet_FSR/model/param_scaler_v3.pkl",
        "params": PARAM_KEYS,
        "data_min": data_min,
        "data_max": data_max,
        "scale": scale,
        "min_": offset,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    print(f"wrote {OUT_PATH}")
    for name, lo, hi in zip(PARAM_KEYS, data_min, data_max):
        print(f"  {name:12s} [{lo:.4g}, {hi:.4g}]")


if __name__ == "__main__":
    main()
