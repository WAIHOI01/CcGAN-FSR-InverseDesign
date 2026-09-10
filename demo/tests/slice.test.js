import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

import { CURVE_BYTES, GRID_N, INVALID, PAYLOAD_OFFSET, getCell, hasCell, parseHeader } from '../slice.js';

const url = (name) => new URL(`./fixtures/${name}`, import.meta.url);
const buf = readFileSync(url('tiny.bin'));
const expected = JSON.parse(readFileSync(url('tiny_expected.json'), 'utf8'));

const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);

test('parses the header written by Python', () => {
  const head = parseHeader(ab);
  assert.equal(head.version, 1);
  assert.equal(head.gridN, expected.grid_n);
  assert.equal(head.payloadOffset, PAYLOAD_OFFSET);
  assert.ok(head.count > 0);
});

test('rejects a bad magic', () => {
  const bad = Uint8Array.from(buf);
  bad.set([0x58, 0x58, 0x58, 0x58], 0);
  assert.throws(() => parseHeader(bad.buffer), /magic/);
});

test('every cell matches the Python-side expectation', () => {
  for (const [key, want] of Object.entries(expected.cells)) {
    const [kPb, kAb] = key.split(',').map(Number);
    const got = getCell(ab, kPb, kAb);

    if (want === null) {
      assert.equal(got, null, `cell ${key} should be empty`);
      continue;
    }

    assert.ok(got, `cell ${key} should exist`);
    assert.equal(got.curve.length, CURVE_BYTES);
    assert.equal(got.params.length, 7);

    const sha = createHash('sha256').update(Buffer.from(got.curve)).digest('hex');
    assert.equal(sha, want.curve_sha, `curve bytes differ for ${key}`);

    assert.deepEqual(Array.from(got.curve.slice(0, 3)), want.first3, `head bytes ${key}`);
    got.params.forEach((v, i) => {
      assert.ok(Math.abs(v - want.params[i]) < 1e-6, `param ${i} of ${key}: ${v} vs ${want.params[i]}`);
    });
  }
});

test('reads a gap cell as invalid without throwing', () => {
  const head = parseHeader(ab);
  const empty = [];
  for (let k = 0; k < head.gridN; k++) {
    for (let j = 0; j < head.gridN; j++) {
      if (getCell(ab, k, j) === null) empty.push([k, j]);
    }
  }
  assert.ok(empty.length > 0, 'fixture should contain at least one empty cell');
});

test('returns null for coordinates off the grid', () => {
  // These must not throw: app.js probes neighbours while snapping the sliders.
  assert.equal(getCell(ab, -1, 0), null);
  assert.equal(getCell(ab, 0, -1), null);
  assert.equal(getCell(ab, GRID_N, 0), null);
  assert.equal(getCell(ab, 0, GRID_N), null);
  assert.equal(getCell(ab, 3.5, 2), null);
});

test('INVALID sentinel is 0xFFFFFFFF', () => {
  assert.equal(INVALID, 0xffffffff);
});

test('hasCell agrees with getCell for every fixture cell', () => {
  for (const [key, want] of Object.entries(expected.cells)) {
    const [kPb, kAb] = key.split(',').map(Number);
    assert.equal(
      hasCell(ab, kPb, kAb),
      getCell(ab, kPb, kAb) !== null,
      `cell ${key} (want ${want === null ? 'empty' : 'populated'})`
    );
  }
});

test('hasCell returns false off-grid and for non-integer coordinates', () => {
  assert.equal(hasCell(ab, -1, 0), false);
  assert.equal(hasCell(ab, 0, -1), false);
  assert.equal(hasCell(ab, GRID_N, 0), false);
  assert.equal(hasCell(ab, 0, GRID_N), false);
  assert.equal(hasCell(ab, 3.5, 2), false);
});
