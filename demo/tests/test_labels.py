import numpy as np
import pytest

from labels import (
    AB_BW_LEVELS_GHZ,
    GRID_N,
    MAX_IDX,
    NUM_FREQ,
    PB_BW_LEVELS_GHZ,
    build_label,
    ghz_to_idx,
    grid_k_to_center_idx,
    idx_to_ghz,
    is_valid_label,
)


def test_idx_ghz_roundtrip():
    for idx in range(NUM_FREQ):
        assert ghz_to_idx(idx_to_ghz(idx)) == pytest.approx(idx)


def test_idx_to_ghz_endpoints():
    assert idx_to_ghz(0) == pytest.approx(2.0)
    assert idx_to_ghz(140) == pytest.approx(16.0)


def test_grid_k_maps_to_even_index():
    assert [grid_k_to_center_idx(k) for k in range(GRID_N)] == list(range(0, 141, 2))


def test_build_label_symmetric_band():
    label = build_label(70, 0.8, 70, 1.4)
    # 0.8 GHz = 8 index steps -> half-width 4 ; 1.4 GHz -> half-width 7
    np.testing.assert_allclose(label, [66.0, 74.0, 63.0, 77.0])


def test_bandwidth_levels_produce_expected_widths():
    for bw in PB_BW_LEVELS_GHZ:
        label = build_label(70, bw, 70, 1.4)
        assert label[1] - label[0] == pytest.approx(bw / 0.1)
    for bw in AB_BW_LEVELS_GHZ:
        label = build_label(70, 0.8, 70, bw)
        assert label[3] - label[2] == pytest.approx(bw / 0.1)


def test_valid_label_accepts_separated_bands():
    assert is_valid_label(build_label(20, 0.8, 120, 1.4))


def test_rejects_out_of_bounds():
    assert not is_valid_label(np.array([-3.0, 5.0, 100.0, 110.0], dtype=np.float32))
    assert not is_valid_label(np.array([135.0, 143.0, 10.0, 20.0], dtype=np.float32))


def test_rejects_overlapping_bands():
    # passband 60..80, absorption 70..90 -> overlap
    assert not is_valid_label(np.array([60.0, 80.0, 70.0, 90.0], dtype=np.float32))


def test_allows_touching_bands():
    # passband ends exactly where absorption begins
    #
    # Deliberate deviation from code/plot_heatmap.py's scan, which rejects
    # touching bands (`if pe >= as_: continue`) and demands at least a one-index
    # gap. Spec section 4.3 makes only *overlap* invalid, so touching is kept
    # permissive here. Such cells score low under the later scoring stage and
    # never reach `recommended`, so there is nothing to gain by refusing them.
    assert is_valid_label(np.array([60.0, 80.0, 80.0, 100.0], dtype=np.float32))


def test_rejects_edge_centred_narrow_band():
    # Deliberate deviation from code/plot_heatmap.py's scan, which clamps with
    # `ps = max(0, ...)` / `pe = min(FREQ_LEN - 1, ...)` and so silently shifts
    # the band the user chose. Here an edge-clipped band is refused instead: a
    # demo that answers a 2.0 GHz request with a band centred at 2.2 GHz is worse
    # than one that says the choice is invalid.
    #
    # 0.4 GHz is the narrowest demo bandwidth: 4 index steps, half-width 2. Even
    # that still runs off the end at the first and last slice.
    assert not is_valid_label(build_label(0, 0.4, 60, 1.4))      # pb would start at -2
    assert not is_valid_label(build_label(140, 0.4, 60, 1.4))    # pb would stop at 142


def test_rejects_inverted_band():
    assert not is_valid_label(np.array([80.0, 60.0, 10.0, 20.0], dtype=np.float32))


def test_max_idx_matches_num_freq():
    assert MAX_IDX == NUM_FREQ - 1
