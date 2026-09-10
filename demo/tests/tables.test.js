import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  AB_BW_LEVELS,
  GRID_N,
  PB_BW_LEVELS,
  buildLabel,
  isValidLabel,
  kToCenterIdx,
  kToGhz,
  sliceFileName,
} from '../tables.js';

test('grid index maps to even frequency index', () => {
  assert.equal(kToCenterIdx(0), 0);
  assert.equal(kToCenterIdx(70), 140);
  assert.equal(GRID_N, 71);
});

test('frequency conversion matches the Python side', () => {
  assert.equal(kToGhz(0), 2.0);
  assert.equal(kToGhz(70), 16.0);
  assert.equal(kToGhz(20), 6.0);
});

test('buildLabel takes grid coordinates, not centre indices', () => {
  // NOTE the signature differs from labels.py. Python's build_label takes a band
  // CENTRE INDEX (the caller applies grid_k_to_center_idx first); buildLabel takes
  // the grid coordinate k and converts internally. Mixing the conventions doubles
  // every band's frequency silently -- the same trap that bit the Python side.
  //
  // k = 70 -> centre index 140. 0.8 GHz = 8 index steps (half-width 4);
  // 1.4 GHz = 14 index steps (half-width 7).
  assert.deepEqual(buildLabel(70, 0.8, 70, 1.4), [136, 144, 133, 147]);

  // Pin the relation the two conventions have to satisfy.
  assert.equal(buildLabel(70, 0.8, 70, 1.4)[0], kToCenterIdx(70) - 4);
  assert.equal(buildLabel(0, 0.4, 0, 0.7)[0], -2);   // half of 0.4 GHz = 2 steps
  assert.equal(buildLabel(0, 0.4, 0, 0.7)[3], 3.5);  // half of 0.7 GHz = 3.5 steps
});

test('bandwidth levels produce exact widths', () => {
  for (const bw of PB_BW_LEVELS) {
    const l = buildLabel(70, bw, 70, 1.4);
    assert.ok(Math.abs((l[1] - l[0]) - bw / 0.1) < 1e-6);
  }
  for (const bw of AB_BW_LEVELS) {
    const l = buildLabel(70, 0.8, 70, bw);
    assert.ok(Math.abs((l[3] - l[2]) - bw / 0.1) < 1e-6);
  }
});

test('validity mirrors the Python rules', () => {
  assert.ok(isValidLabel(buildLabel(20, 0.8, 60, 1.4)));
  assert.ok(!isValidLabel([-3, 5, 100, 110]));
  assert.ok(!isValidLabel([135, 143, 10, 20]));
  assert.ok(!isValidLabel([60, 80, 70, 90]));
  assert.ok(!isValidLabel([80, 60, 10, 20]));
  assert.ok(isValidLabel([60, 80, 80, 100]));
});

test('slice filename matches precompute.py', () => {
  assert.equal(sliceFileName('ccgan_hard', 1.4, 0.7), 'ccgan_hard_pb1.4_ab0.7.bin');
  assert.equal(sliceFileName('cgan', 0.4, 2.3), 'cgan_pb0.4_ab2.3.bin');
});
