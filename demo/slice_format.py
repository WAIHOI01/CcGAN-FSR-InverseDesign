"""Binary container for one (model, passband-bw, absorption-bw) slice.

Layout (all little-endian):

    offset  size  field
    0       4     magic "FSRS"
    4       2     version u16 (=1)
    6       2     grid_n  u16 (=71)
    8       1     model_id u8
    9       1     pad u8
    10      4     pb_bw_ghz f32
    14      4     ab_bw_ghz f32
    18      4     payload_offset u32
    22      4     count u32 (number of stored cells)
    26      6     reserved zero padding
    32      N*N*4 index    u32 payload offset per cell, 0xFFFFFFFF = invalid
    ...     payload       per valid cell: 423B curve + 28B params

A dense grid is used so a lookup is O(1) with no search.
"""

import struct

import numpy as np

from labels import GRID_N

MAGIC = b"FSRS"
VERSION = 1
HEADER_SIZE = 32
INDEX_SIZE = GRID_N * GRID_N * 4
PAYLOAD_OFFSET = HEADER_SIZE + INDEX_SIZE
INVALID = 0xFFFFFFFF
CURVE_BYTES = 423
PARAM_BYTES = 28
CELL_BYTES = CURVE_BYTES + PARAM_BYTES

_HEADER = struct.Struct("<4sHHBBffII")   # 26 bytes; padded to HEADER_SIZE
assert _HEADER.size <= HEADER_SIZE


def quantize_curve(curve):
    """float in [0,1] -> uint8 in [0,255]."""
    arr = np.asarray(curve, dtype=np.float64)
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def dequantize_curve(curve_u8):
    """uint8 in [0,255] -> float32 in [0,1]."""
    return np.asarray(curve_u8, dtype=np.float32) / np.float32(255.0)


def pack_slice(model_id, pb_bw_ghz, ab_bw_ghz, cells):
    """cells: {(k_pb, k_ab): (uint8[423], float32[7])} -> bytes."""
    index = np.full(GRID_N * GRID_N, INVALID, dtype="<u4")
    payload = bytearray()

    for (k_pb, k_ab), (curve, params) in cells.items():
        if not (0 <= k_pb < GRID_N and 0 <= k_ab < GRID_N):
            raise ValueError(f"grid coordinate out of range: ({k_pb}, {k_ab})")
        curve = np.ascontiguousarray(curve, dtype=np.uint8)
        params = np.ascontiguousarray(params, dtype="<f4")
        if curve.shape != (CURVE_BYTES,):
            raise ValueError(f"curve must be ({CURVE_BYTES},), got {curve.shape}")
        if params.shape != (7,):
            raise ValueError(f"params must be (7,), got {params.shape}")

        index[k_pb * GRID_N + k_ab] = len(payload)
        payload += curve.tobytes()
        payload += params.tobytes()

    header = _HEADER.pack(
        MAGIC, VERSION, GRID_N, int(model_id), 0,
        float(pb_bw_ghz), float(ab_bw_ghz), PAYLOAD_OFFSET, len(cells),
    )
    header += b"\x00" * (HEADER_SIZE - len(header))
    return header + index.tobytes() + bytes(payload)


def unpack_header(buf):
    if len(buf) < HEADER_SIZE:
        raise ValueError(f"buffer too short for header: {len(buf)} bytes")
    magic, version, grid_n, model_id, _pad, pb_bw, ab_bw, payload_off, count = \
        _HEADER.unpack_from(buf, 0)

    if magic != MAGIC:
        raise ValueError(f"bad magic: {magic!r}, expected {MAGIC!r}")
    if version != VERSION:
        raise ValueError(f"unsupported version {version}, expected {VERSION}")
    if grid_n != GRID_N:
        raise ValueError(f"grid_n {grid_n}, expected {GRID_N}")
    if payload_off != PAYLOAD_OFFSET:
        raise ValueError(f"payload_offset {payload_off}, expected {PAYLOAD_OFFSET}")

    return {
        "magic": magic,
        "version": version,
        "grid_n": grid_n,
        "model_id": model_id,
        "pb_bw_ghz": pb_bw,
        "ab_bw_ghz": ab_bw,
        "payload_offset": payload_off,
        "count": count,
    }


def get_cell(buf, k_pb, k_ab):
    """Return (curve_uint8[423], params_float32[7]) or None when the cell is empty."""
    offset = int(
        np.frombuffer(
            buf, dtype="<u4", count=1, offset=HEADER_SIZE + (k_pb * GRID_N + k_ab) * 4
        )[0]
    )
    if offset == INVALID:
        return None

    base = PAYLOAD_OFFSET + offset
    curve = np.frombuffer(buf, dtype=np.uint8, count=CURVE_BYTES, offset=base)
    params = np.frombuffer(buf, dtype="<f4", count=7, offset=base + CURVE_BYTES)
    return curve, params
