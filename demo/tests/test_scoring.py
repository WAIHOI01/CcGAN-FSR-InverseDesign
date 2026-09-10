import numpy as np
import pytest

from labels import build_label
from models_io import generate_curve, load_engine, predict_params
from scoring import params_in_range, score_cells, self_consistency


@pytest.fixture(scope="module")
def engine():
    return load_engine()


@pytest.fixture(scope="module")
def sample(engine):
    label = build_label(20, 0.8, 120, 1.4)
    curve = generate_curve(engine, "ccgan_soft", label)
    params = predict_params(engine, curve.reshape(-1))
    return curve, params


def test_params_in_range_accepts_retrieved(engine, sample):
    """A curve the generator actually produced should retrieve in-range params."""
    _, params = sample
    assert params_in_range(engine, params)


def test_params_in_range_rejects_out_of_range(engine):
    bad = np.array([[0.05, 3.0, 0.2, 5.0, 1.0, 3.0, 0.25]], dtype=np.float32)  # d too small
    assert not params_in_range(engine, bad)

    good = np.array([[0.4, 3.0, 0.2, 5.0, 1.0, 3.0, 0.25]], dtype=np.float32)
    assert params_in_range(engine, good)


def test_self_consistency_is_bounded(engine, sample):
    curve, _ = sample
    score = self_consistency(engine, np.stack([curve]))
    assert score.shape == (1,)
    assert 0.0 <= score[0] <= 1.0


def test_self_consistency_penalises_a_mismatched_curve(engine, sample):
    curve, _ = sample
    good = self_consistency(engine, np.stack([curve]))[0]

    inverted = np.stack([1.0 - curve])           # deliberately wrong curve
    bad = self_consistency(engine, inverted)[0]
    assert bad < good


def test_score_cells_shape_and_bounds(engine, sample):
    curve, params = sample
    out = score_cells(engine, np.stack([curve]), params)

    assert out["params_ok"].shape == (1,)
    assert out["score"].shape == (1,)
    assert 0.0 <= out["score"][0] <= 1.0


def test_score_is_zero_when_params_out_of_range(engine, sample):
    curve, _ = sample
    bad = np.array([[9.9, 3.0, 0.2, 5.0, 1.0, 3.0, 0.25]], dtype=np.float32)
    out = score_cells(engine, np.stack([curve]), bad)
    assert not out["params_ok"][0]
    assert out["score"][0] == pytest.approx(0.0)
