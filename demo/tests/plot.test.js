// The curve the demo draws is resampled through a monotone cubic. These tests pin
// the two properties that make that honest - it passes through every stored sample,
// and it never leaves the interval between two neighbouring samples - plus the flat
// and monotone cases, which are where the tangent clamping actually engages.

import test from 'node:test';
import assert from 'node:assert/strict';

import { smoothCurve } from '../plot.js';

const SUBDIV = 8;

// Shaped like the curves in the demo: a passband dip and a separate absorption peak.
function sampleCurve() {
  const ys = new Float64Array(141);
  for (let i = 0; i < 141; i++) {
    const pb = Math.exp(-((i - 55) ** 2) / 40);
    const ab = Math.exp(-((i - 110) ** 2) / 60);
    ys[i] = 0.15 + 0.6 * pb - 0.1 * ab + 0.05 * Math.sin(i / 3);
  }
  return ys;
}

test('resampling produces subdiv vertices per stored interval', () => {
  const ys = sampleCurve();
  const out = smoothCurve(ys, SUBDIV);
  assert.equal(out.length, (141 - 1) * SUBDIV + 1);
});

test('every stored sample survives the resampling unchanged', () => {
  const ys = sampleCurve();
  const out = smoothCurve(ys, SUBDIV);

  for (let i = 0; i < ys.length; i++) {
    assert.equal(out[i * SUBDIV], ys[i], `sample ${i} moved`);
  }
});

test('no output value leaves the interval of its own two neighbours', () => {
  const ys = sampleCurve();
  const out = smoothCurve(ys, SUBDIV);
  const last = ys.length - 2;

  for (let j = 0; j < out.length; j++) {
    const i = Math.min(Math.floor(j / SUBDIV), last);
    const lo = Math.min(ys[i], ys[i + 1]);
    const hi = Math.max(ys[i], ys[i + 1]);
    // The bound is what separates monotone cubic from Catmull-Rom: an overshoot here
    // would draw an S-parameter value the model never produced.
    assert.ok(
      out[j] >= lo - 1e-12 && out[j] <= hi + 1e-12,
      `output ${j} = ${out[j]} outside [${lo}, ${hi}]`,
    );
  }
});

test('a flat series stays exactly flat', () => {
  const ys = new Float64Array(141).fill(0.42);
  const out = smoothCurve(ys, SUBDIV);

  for (let j = 0; j < out.length; j++) {
    assert.ok(Number.isFinite(out[j]), `output ${j} not finite`);
    assert.ok(Math.abs(out[j] - 0.42) < 1e-12, `output ${j} = ${out[j]} drifted off the plateau`);
  }
});

test('a monotone series is not made to wiggle', () => {
  const ys = new Float64Array(141);
  for (let i = 0; i < 141; i++) ys[i] = i / 140;

  const out = smoothCurve(ys, SUBDIV);
  for (let j = 1; j < out.length; j++) {
    assert.ok(out[j] >= out[j - 1] - 1e-12, `output ${j} went backwards`);
  }
});

test('a real slice curve stays inside [0, 1] end to end', () => {
  const ys = sampleCurve();
  const out = smoothCurve(ys, SUBDIV);

  for (let j = 0; j < out.length; j++) {
    assert.ok(out[j] >= 0 && out[j] <= 1, `output ${j} = ${out[j]} escaped the value range`);
  }
});
