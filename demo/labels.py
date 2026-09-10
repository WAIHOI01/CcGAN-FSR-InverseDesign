"""Frequency-index <-> GHz conversions, band-label construction, and validity.

A band label is the 4-tuple [pb_start, pb_stop, ab_start, ab_stop] in *frequency
index* units, matching the convention the generators and the heatmap scan use:
    freq(GHz) = 2.0 + 0.1 * index,  index in [0, 140]
"""

import numpy as np

FREQ_START_GHZ = 2.0
FREQ_STEP_GHZ = 0.1
NUM_FREQ = 141
MAX_IDX = float(NUM_FREQ - 1)          # 140.0

# Slice grid: band centres sit on a 0.2 GHz lattice -> every other frequency index
GRID_STEP_GHZ = 0.2
GRID_N = 71                            # centres at index 0, 2, ..., 140

PB_BW_LEVELS_GHZ = (0.4, 0.8, 1.4)
AB_BW_LEVELS_GHZ = (0.7, 1.4, 2.3)

PARAM_KEYS = ["d", "diff_r", "gap_sq", "r_sq", "r_sq_sm", "t_sublayer", "w_sq_sm"]


def idx_to_ghz(idx):
    return FREQ_START_GHZ + FREQ_STEP_GHZ * np.asarray(idx, dtype=np.float64)


def ghz_to_idx(ghz):
    return (np.asarray(ghz, dtype=np.float64) - FREQ_START_GHZ) / FREQ_STEP_GHZ


def grid_k_to_center_idx(k):
    """Grid coordinate (0..70) -> frequency index (0, 2, ..., 140)."""
    k = int(k)
    if not 0 <= k < GRID_N:
        raise ValueError(f"grid index {k} out of range [0, {GRID_N})")
    return 2 * k


def build_label(pb_center_idx, pb_bw_ghz, ab_center_idx, ab_bw_ghz):
    """Centres are frequency indices; bandwidths are in GHz. Returns float32[4]."""
    pb_half = float(pb_bw_ghz) / FREQ_STEP_GHZ / 2.0
    ab_half = float(ab_bw_ghz) / FREQ_STEP_GHZ / 2.0
    return np.array(
        [
            float(pb_center_idx) - pb_half,
            float(pb_center_idx) + pb_half,
            float(ab_center_idx) - ab_half,
            float(ab_center_idx) + ab_half,
        ],
        dtype=np.float32,
    )


def is_valid_label(label):
    """False when a band leaves [0, MAX_IDX], is inverted/empty, or overlaps.

    This is spec section 4.3: the only invalid conditions are an overlap between
    the two bands, or either band leaving [0, MAX_IDX]. Touching bands
    (pb_stop == ab_start) are allowed.

    This differs BY DESIGN from the scan in code/plot_heatmap.py, which clamps
    bands at the [0, 140] edges and requires a gap between the two bands. Do not
    assume parity: here an edge-clipped band is rejected rather than silently
    moved to fit, and only a real overlap is refused.
    """
    pb_start, pb_stop, ab_start, ab_stop = (float(v) for v in label)
    if pb_start < 0.0 or pb_stop > MAX_IDX:
        return False
    if ab_start < 0.0 or ab_stop > MAX_IDX:
        return False
    if pb_stop <= pb_start or ab_stop <= ab_start:
        return False
    # half-open overlap test; equality is allowed
    if pb_start < ab_stop and ab_start < pb_stop:
        return False
    return True
