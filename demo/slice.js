// Reads the .bin slices produced by precompute.py. Shared by the browser and by
// the Node cross-check test, so it must stay free of DOM dependencies.
//
// Layout is documented in slice_format.py and must stay in lockstep with it.

export const GRID_N = 71;
export const HEADER_SIZE = 32;
export const INDEX_SIZE = GRID_N * GRID_N * 4;
export const PAYLOAD_OFFSET = HEADER_SIZE + INDEX_SIZE;
export const INVALID = 0xffffffff;
export const CURVE_BYTES = 423;
export const PARAM_COUNT = 7;
export const MAGIC = 'FSRS';

export function parseHeader(buffer) {
  const dv = new DataView(buffer);

  let magic = '';
  for (let i = 0; i < 4; i++) magic += String.fromCharCode(dv.getUint8(i));
  if (magic !== MAGIC) throw new Error(`bad magic: "${magic}"`);

  const version = dv.getUint16(4, true);
  if (version !== 1) throw new Error(`unsupported version ${version}`);

  const gridN = dv.getUint16(6, true);
  if (gridN !== GRID_N) throw new Error(`grid_n ${gridN}, expected ${GRID_N}`);

  const payloadOffset = dv.getUint32(18, true);
  if (payloadOffset !== PAYLOAD_OFFSET) {
    throw new Error(`payload_offset ${payloadOffset}, expected ${PAYLOAD_OFFSET}`);
  }

  return {
    version,
    gridN,
    modelId: dv.getUint8(8),
    pbBw: dv.getFloat32(10, true),
    abBw: dv.getFloat32(14, true),
    payloadOffset,
    count: dv.getUint32(22, true),
  };
}

export function getCell(buffer, kPb, kAb) {
  // Out-of-range coordinates return null rather than reading past the index into
  // the payload and throwing a RangeError from the Uint8Array view. The slider
  // snapping in app.js probes neighbouring cells and must never surface an error
  // (spec §6), so "not a cell" and "off the grid" have to look the same here.
  if (!Number.isInteger(kPb) || !Number.isInteger(kAb)) return null;
  if (kPb < 0 || kPb >= GRID_N || kAb < 0 || kAb >= GRID_N) return null;

  const dv = new DataView(buffer);
  const slot = HEADER_SIZE + (kPb * GRID_N + kAb) * 4;
  const offset = dv.getUint32(slot, true);

  if (offset === INVALID) return null;

  const base = PAYLOAD_OFFSET + offset;
  const curve = new Uint8Array(buffer, base, CURVE_BYTES);

  const params = new Float32Array(PARAM_COUNT);
  for (let i = 0; i < PARAM_COUNT; i++) {
    params[i] = dv.getFloat32(base + CURVE_BYTES + i * 4, true);
  }

  return { curve, params };
}

// Cheap "does this slot hold bytes" test. Same off-grid / non-integer guards as
// getCell, but reads only the index word and returns a boolean, so it does not
// materialise the Uint8Array / Float32Array views. snapToData probes thousands of
// slots per drag event and only needs this one bit.
export function hasCell(buffer, kPb, kAb) {
  if (!Number.isInteger(kPb) || !Number.isInteger(kAb)) return false;
  if (kPb < 0 || kPb >= GRID_N || kAb < 0 || kAb >= GRID_N) return false;

  const dv = new DataView(buffer);
  const slot = HEADER_SIZE + (kPb * GRID_N + kAb) * 4;
  return dv.getUint32(slot, true) !== INVALID;
}

// uint8 [0,255] -> three float curves in [0,1], ordered S11 | S21 | AR.
export function splitCurve(curveU8) {
  const n = 141;
  const out = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < n; i++) out[c][i] = curveU8[c * n + i] / 255;
  }
  return out;
}
