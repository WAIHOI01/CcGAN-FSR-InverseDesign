import numpy as np
import pytest

from labels import GRID_N
from slice_format import (
    CELL_BYTES,
    CURVE_BYTES,
    HEADER_SIZE,
    INDEX_SIZE,
    INVALID,
    MAGIC,
    PARAM_BYTES,
    PAYLOAD_OFFSET,
    dequantize_curve,
    get_cell,
    pack_slice,
    quantize_curve,
    unpack_header,
)


def _fake_cell(seed):
    rng = np.random.default_rng(seed)
    curve = rng.integers(0, 256, size=CURVE_BYTES, dtype=np.uint8)
    params = rng.uniform(0.0, 8.0, size=7).astype(np.float32)
    return curve, params


def test_constants_are_consistent():
    assert INDEX_SIZE == GRID_N * GRID_N * 4
    assert PAYLOAD_OFFSET == HEADER_SIZE + INDEX_SIZE
    assert CELL_BYTES == CURVE_BYTES + PARAM_BYTES == 451


def test_quantize_roundtrip_within_one_step():
    curve = np.linspace(0.0, 1.0, CURVE_BYTES, dtype=np.float32)
    back = dequantize_curve(quantize_curve(curve))
    assert np.abs(back - curve).max() <= 1.0 / 255 + 1e-6


def test_quantize_clamps_out_of_range():
    got = quantize_curve(np.array([-0.5, 0.0, 0.5, 1.0, 1.5], dtype=np.float32))
    np.testing.assert_array_equal(got, np.array([0, 0, 128, 255, 255], dtype=np.uint8))


def test_header_roundtrip():
    buf = pack_slice(2, 0.8, 1.4, {(0, 0): _fake_cell(1)})
    head = unpack_header(buf)
    assert head["magic"] == MAGIC
    assert head["version"] == 1
    assert head["grid_n"] == GRID_N
    assert head["model_id"] == 2
    assert head["pb_bw_ghz"] == pytest.approx(0.8)
    assert head["ab_bw_ghz"] == pytest.approx(1.4)
    assert head["payload_offset"] == PAYLOAD_OFFSET
    assert head["count"] == 1


def test_get_cell_roundtrip():
    cells = {(3, 7): _fake_cell(1), (60, 12): _fake_cell(2), (70, 70): _fake_cell(3)}
    buf = pack_slice(0, 0.4, 0.7, cells)

    for key, (curve, params) in cells.items():
        got_curve, got_params = get_cell(buf, *key)
        np.testing.assert_array_equal(got_curve, curve)
        np.testing.assert_array_equal(got_params, params)


def test_empty_cells_read_back_as_none():
    buf = pack_slice(0, 0.4, 0.7, {(3, 7): _fake_cell(1)})
    assert get_cell(buf, 0, 0) is None
    assert get_cell(buf, 70, 70) is None


def test_index_is_zero_filled_for_invalid_cells():
    buf = pack_slice(0, 0.4, 0.7, {(3, 7): _fake_cell(1)})
    index = np.frombuffer(buf, dtype="<u4", count=GRID_N * GRID_N, offset=HEADER_SIZE)
    assert (index == INVALID).sum() == GRID_N * GRID_N - 1
    assert index[3 * GRID_N + 7] == 0


def test_declared_size_matches_actual():
    cells = {(i, i): _fake_cell(i) for i in range(5)}
    buf = pack_slice(1, 1.4, 2.3, cells)
    assert len(buf) == PAYLOAD_OFFSET + 5 * CELL_BYTES


def test_bad_magic_rejected():
    buf = bytearray(pack_slice(0, 0.4, 0.7, {}))
    buf[0:4] = b"XXXX"
    with pytest.raises(ValueError, match="magic"):
        unpack_header(bytes(buf))
