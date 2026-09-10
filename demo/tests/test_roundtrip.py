import json
import os

import numpy as np
import pytest

from labels import GRID_N, build_label, grid_k_to_center_idx
from models_io import generate_curves, load_engine
from precompute import build_slice, slice_filename
from slice_format import CELL_BYTES, PAYLOAD_OFFSET, dequantize_curve, get_cell, unpack_header

FIXTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
SMALL_GRID = 8


@pytest.fixture(scope="module")
def engine():
    return load_engine(["cgan"])


@pytest.fixture(scope="module")
def small_slice(engine):
    # Bandwidths are the NARROWEST pair on purpose. A small grid only spans band
    # centres 2.0 .. 2.0+0.2*(grid_n-1) GHz, and two bands are disjoint only when
    # their centres are >= (pb_bw + ab_bw) / 0.2 grid steps apart. At 8x8 the
    # 0.8/1.4 pair admits ZERO valid cells (verified); 0.4/0.7 admits 16 of 64.
    blob, meta = build_slice(engine, "cgan", 0.4, 0.7, grid_n=SMALL_GRID)
    return blob, meta


def test_slice_filename_format():
    assert slice_filename("ccgan_hard", 1.4, 0.7) == "ccgan_hard_pb1.4_ab0.7.bin"


def test_slice_header(small_slice):
    blob, _ = small_slice
    head = unpack_header(blob)
    assert head["pb_bw_ghz"] == pytest.approx(0.4)
    assert head["ab_bw_ghz"] == pytest.approx(0.7)


def test_only_valid_cells_are_stored(small_slice):
    blob, _ = small_slice
    head = unpack_header(blob)
    assert 0 < head["count"] < SMALL_GRID * SMALL_GRID  # sparse: some cells are invalid


def test_cells_outside_the_small_grid_are_invalid(small_slice):
    blob, _ = small_slice
    assert get_cell(blob, GRID_N - 1, GRID_N - 1) is None


def test_size_matches_declared_count(small_slice):
    blob, _ = small_slice
    head = unpack_header(blob)
    assert len(blob) == PAYLOAD_OFFSET + head["count"] * CELL_BYTES


def test_stored_curve_matches_generator_within_quantisation(engine, small_slice):
    """The whole point of the slice: what the browser draws is what the model made."""
    blob, _ = small_slice

    stored = {}
    for k_pb in range(SMALL_GRID):
        for k_ab in range(SMALL_GRID):
            cell = get_cell(blob, k_pb, k_ab)
            if cell is not None:
                stored[(k_pb, k_ab)] = cell

    assert stored, "expected at least one valid cell"
    # Regenerate ALL stored cells, not a subset: on CUDA the ConvTranspose stack
    # selects its cuDNN algorithm per batch size, so a different batch yields curves
    # shifted by ~0.007 — far beyond the 1/255 quantisation tolerance. Matching
    # build_slice's chunk batch size makes fresh[i] bit-identical to the stored source.
    keys = list(stored)

    labels = np.stack(
        [
            build_label(grid_k_to_center_idx(k_pb), 0.4, grid_k_to_center_idx(k_ab), 0.7)
            for k_pb, k_ab in keys
        ]
    )
    fresh = generate_curves(engine, "cgan", labels, fixed_noise=engine.fixed_noise)

    for i, key in enumerate(keys):
        curve_u8, _ = stored[key]
        decoded = dequantize_curve(curve_u8).reshape(3, 141)
        assert np.abs(decoded - fresh[i]).max() <= 1.0 / 255 + 1e-5, key


def test_recommended_entries_reference_stored_cells(small_slice):
    blob, meta = small_slice
    assert isinstance(meta["recommended"], list)
    for entry in meta["recommended"]:
        k_pb, k_ab = entry["k_pb"], entry["k_ab"]
        assert get_cell(blob, k_pb, k_ab) is not None
        assert 0.0 <= entry["score"] <= 1.0

    scores = [e["score"] for e in meta["recommended"]]
    assert scores == sorted(scores, reverse=True), scores


def test_writes_fixture_for_the_node_test(small_slice):
    """Emit a tiny .bin plus expected values for the cross-language test."""
    blob, _ = small_slice

    expected = {}
    for k_pb in range(SMALL_GRID):
        for k_ab in range(SMALL_GRID):
            cell = get_cell(blob, k_pb, k_ab)
            if cell is None:
                expected[f"{k_pb},{k_ab}"] = None
                continue
            curve_u8, params = cell
            expected[f"{k_pb},{k_ab}"] = {
                "curve_sha": _sha(curve_u8.tobytes()),
                "first3": [int(v) for v in curve_u8[:3]],
                "params": [float(v) for v in params],
            }

    bin_path = os.path.join(FIXTURE_DIR, "tiny.bin")
    json_path = os.path.join(FIXTURE_DIR, "tiny_expected.json")
    payload = {"grid_n": GRID_N, "small_grid": SMALL_GRID, "cells": expected}

    # Per-file, not pair-wise. An `exists(a) and exists(b)` gate writes BOTH files
    # whenever either is missing, so deleting just one of them silently overwrites
    # the surviving tracked file - the exact failure this guard exists to prevent.
    # Compare whatever is present; bootstrap whatever is absent. Nothing that
    # already exists is ever written.
    stale = []
    if os.path.exists(bin_path):
        with open(bin_path, "rb") as fh:
            if fh.read() != blob:
                stale.append(bin_path)
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as fh:
            if json.load(fh) != payload:
                stale.append(json_path)
    if stale:
        pytest.fail(
            "fixture(s) no longer match what this run produces:\n"
            + "\n".join(f"    {p}" for p in stale)
            + "\nThat is expected when the device, torch version, or cuDNN algorithm\n"
            "selection changes - generate_curves is not bit-stable across them.\n"
            "The fixture is committed so Task 8's Node test runs on a fresh clone,\n"
            "so regenerating it must be deliberate: delete the file(s) named above\n"
            "and re-run this test, then commit the result."
        )

    os.makedirs(FIXTURE_DIR, exist_ok=True)
    if not os.path.exists(bin_path):
        with open(bin_path, "wb") as fh:
            fh.write(blob)
    if not os.path.exists(json_path):
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    # A step that only writes files can never fail, which makes it useless as a
    # test. Assert the fixture is one the Node cross-language test can actually use.
    assert os.path.getsize(bin_path) == len(blob), "tiny.bin truncated on write"
    assert os.path.getsize(json_path) > 0, "tiny_expected.json is empty"
    assert any(v is not None for v in expected.values()), "fixture carries no valid cells"


def _sha(data):
    import hashlib

    return hashlib.sha256(data).hexdigest()
