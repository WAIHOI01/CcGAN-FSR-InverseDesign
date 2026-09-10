import numpy as np
import pytest
import torch

from labels import MAX_IDX, build_label
from models_io import (
    CURVE_DIM,
    MODEL_IDS,
    generate_curve,
    generate_curves,
    load_engine,
    predict_params,
)


@pytest.fixture(scope="module")
def engine():
    return load_engine()


def test_all_four_models_load(engine):
    assert set(engine.generators) == {"cgan", "ccgan_hard", "ccgan_soft"}
    assert engine.sampler is not None          # cDDPM
    assert engine.inverse is not None
    assert engine.forward is not None


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_curve_shape_and_range(engine, model_id):
    label = build_label(20, 0.8, 120, 1.4)
    curve = generate_curve(engine, model_id, label)

    assert curve.shape == (3, 141)
    assert curve.dtype == np.float32
    assert np.isfinite(curve).all()
    assert curve.min() >= -1e-6, f"{model_id} min {curve.min()}"
    assert curve.max() <= 1.0 + 1e-6, f"{model_id} max {curve.max()}"


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_params_shape_and_finite(engine, model_id):
    label = build_label(20, 0.8, 120, 1.4)
    curve = generate_curve(engine, model_id, label)
    params = predict_params(engine, curve.reshape(-1))

    assert params.shape == (1, 7)
    assert np.isfinite(params).all()


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_gan_models_are_deterministic_given_fixed_noise(engine, model_id):
    if model_id == "cddpm":
        pytest.skip("cDDPM determinism is covered by the seed test below")
    label = build_label(30, 0.4, 100, 2.3)
    a = generate_curve(engine, model_id, label, fixed_noise=engine.fixed_noise)
    b = generate_curve(engine, model_id, label, fixed_noise=engine.fixed_noise)
    np.testing.assert_array_equal(a, b)


def test_cddpm_is_reproducible_under_a_fixed_seed(engine):
    label = build_label(30, 0.4, 100, 2.3)
    a = generate_curve(engine, "cddpm", label, seed=1234)
    b = generate_curve(engine, "cddpm", label, seed=1234)
    np.testing.assert_array_equal(a, b)


def test_batched_matches_single(engine):
    labels = np.stack(
        [
            build_label(10, 0.8, 100, 1.4),
            build_label(30, 0.8, 120, 1.4),
        ]
    )
    batched = generate_curves(engine, "ccgan_hard", labels, fixed_noise=engine.fixed_noise)
    for i, label in enumerate(labels):
        single = generate_curve(engine, "ccgan_hard", label, fixed_noise=engine.fixed_noise)
        np.testing.assert_allclose(batched[i], single, rtol=0, atol=1e-5)


def test_predict_params_accepts_flat_and_channeled(engine):
    label = build_label(20, 0.8, 120, 1.4)
    curve = generate_curve(engine, "ccgan_soft", label)
    flat = predict_params(engine, curve.reshape(-1))
    chan = predict_params(engine, curve)
    np.testing.assert_allclose(flat, chan, rtol=0, atol=1e-6)


def test_retrieved_params_land_inside_table_i(engine):
    """A well-supported label should retrieve in-range physical parameters."""
    label = build_label(20, 0.8, 120, 1.4)
    curve = generate_curve(engine, "ccgan_soft", label)
    params = predict_params(engine, curve.reshape(-1))

    lo = np.asarray(engine.data_min)
    hi = np.asarray(engine.data_max)
    assert (params >= lo - 1e-3).all(), params
    assert (params <= hi + 1e-3).all(), params


def test_curve_dim_matches_423():
    assert CURVE_DIM == 3 * 141
