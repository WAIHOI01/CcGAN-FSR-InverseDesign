import json
import os
import sys

import numpy as np
import pytest

DEMO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(DEMO_DIR)
JSON_PATH = os.path.join(DEMO_DIR, "scaler_v3.json")
PKL_PATH = os.path.join(
    PROJECT_ROOT, "v3_inverse_multibranch_resnet_FSR", "model", "param_scaler_v3.pkl"
)

PARAM_KEYS = ["d", "diff_r", "gap_sq", "r_sq", "r_sq_sm", "t_sublayer", "w_sq_sm"]


@pytest.fixture(scope="module")
def payload():
    with open(JSON_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def test_json_shape(payload):
    for key in ("params", "data_min", "data_max", "scale", "min_"):
        assert len(payload[key]) == 7, key
    assert payload["params"] == PARAM_KEYS


def test_matches_live_sklearn_scaler(payload):
    """JSON 必须与真实 pickle 的 inverse_transform 数值一致。"""
    joblib = pytest.importorskip("joblib")
    scaler = joblib.load(PKL_PATH)

    probe = np.linspace(0.0, 1.0, 7 * 5, dtype=np.float64).reshape(-1, 7)
    expected = scaler.inverse_transform(probe)

    scale = np.asarray(payload["scale"], dtype=np.float64)
    offset = np.asarray(payload["min_"], dtype=np.float64)
    actual = probe * scale + offset

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
