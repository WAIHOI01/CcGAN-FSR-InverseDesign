// Minimal Canvas line plot for a single 141-point curve over 2.0-16.0 GHz.

const FREQ_START = 2.0;
const FREQ_END = 16.0;
const N = 141;

const PAD = { top: 14, right: 10, bottom: 20, left: 34 };
const Y_MIN = 0.0;
const Y_MAX = 1.05;

const COLOR_LINE = '#4f9cf9';

// Band highlight fills, keyed by which band is being marked. S11 and S21 carry the
// passband and AR carries the absorption band; drawing all three in one colour made
// the AR highlight read as a passband marker. These fallbacks mirror `--pb` / `--ab`
// in style.css and are only reached if the custom property is missing.
const BAND_FALLBACK = { pb: '#2d7ff9', ab: '#f9a13b' };

// Sub-segments per stored sample when stroking the curve. At the demo's ~1300px plot
// width the 141 samples sit ~9.4px apart, so 8 sub-steps put a vertex every ~1.2px -
// below one device pixel, i.e. no visible cornering. Stretching the canvas to 4K only
// doubles that to ~2.4px, still smooth.
const SUBDIV = 8;

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name);
  return v && v.trim() ? v.trim() : fallback;
}

function resize(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

// One-sided three-point endpoint tangent, with the shape-preserving guards from
// Fritsch-Carlson: never point back into the interval the endpoint bounds, and never
// let the endpoint slant exceed three times that interval's own secant.
function edgeTangent(d0, d1) {
  let v = (3 * d0 - d1) / 2;
  if (v * d0 <= 0) v = 0;
  else if (d0 * d1 < 0 && Math.abs(v) > 3 * Math.abs(d0)) v = 3 * d0;
  return v;
}

/**
 * Shape-preserving cubic tangents (Fritsch-Carlson, as in SciPy's PCHIP) for a
 * series sampled at unit spacing.
 *
 * An interior tangent is the harmonic mean of its two neighbouring secants, or
 * exactly zero where the data turns around. That zero is the whole point: at a local
 * extremum the tangent points the way the curve is about to go, so a segment leading
 * up to a peak arrives flat instead of still climbing. Averaging the two secants
 * instead (the obvious first cut) leaves the tangent pointing down at a peak, which
 * makes the cubic crest above the peak by ~10% of the segment's own rise before
 * coming back - a value the model never produced. The classic alpha^2+beta^2 <= 9
 * clamp does NOT fix that: it only guarantees a monotone interpolant for monotone
 * *data*, and an S-parameter curve turns around constantly.
 *
 * The construction is affine-equivariant (every tangent is a ratio of secants), so
 * splining in pixel space gives exactly the shape of splining the raw values.
 *
 * @param {ArrayLike<number>} ys
 * @returns {Float64Array} dy/d(index) at each sample
 */
function pchipTangents(ys) {
  const n = ys.length;
  const d = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) d[i] = ys[i + 1] - ys[i];

  const m = new Float64Array(n);
  m[0] = edgeTangent(d[0], d[1]);
  m[n - 1] = edgeTangent(d[n - 2], d[n - 3]);

  for (let i = 1; i < n - 1; i++) {
    // Opposite signs (or a flat interval) mean node i is a local extremum.
    if (d[i - 1] * d[i] <= 0) m[i] = 0;
    else m[i] = (2 * d[i - 1] * d[i]) / (d[i - 1] + d[i]);
  }
  return m;
}

/**
 * Resample `ys` along a shape-preserving cubic that passes through every input
 * sample and never leaves the interval between two neighbours.
 *
 * Needs at least 3 samples (the endpoint tangents read two secants each).
 *
 * @param {ArrayLike<number>} ys
 * @param {number} subdiv  sub-segments per interval
 * @returns {Float64Array} length (ys.length - 1) * subdiv + 1
 */
export function smoothCurve(ys, subdiv) {
  const n = ys.length;
  const m = pchipTangents(ys);
  const out = new Float64Array((n - 1) * subdiv + 1);
  let o = 0;
  out[o++] = ys[0];

  for (let i = 0; i < n - 1; i++) {
    const p0 = ys[i];
    const p1 = ys[i + 1];
    const m0 = m[i];
    const m1 = m[i + 1];

    for (let s = 1; s <= subdiv; s++) {
      const t = s / subdiv;
      const t2 = t * t;
      const t3 = t2 * t;
      // Hermite basis. The interval is one sample wide and the tangents are already
      // per-sample, so no interval width multiplies them.
      out[o++] =
        (2 * t3 - 3 * t2 + 1) * p0 +
        (t3 - 2 * t2 + t) * m0 +
        (-2 * t3 + 3 * t2) * p1 +
        (t3 - t2) * m1;
    }
  }
  return out;
}

/**
 * @param {HTMLCanvasElement} canvas
 * @param {Float32Array} curve   141 values in [0, 1]
 * @param {[number, number]|null} band  frequency-index range to highlight
 * @param {'pb'|'ab'} [bandKind]  which band `band` is; defaults to the passband
 */
export function drawCurve(canvas, curve, band, bandKind) {
  const { ctx, w, h } = resize(canvas);
  const plotW = w - PAD.left - PAD.right;
  const plotH = h - PAD.top - PAD.bottom;

  const y = (v) => PAD.top + (1 - (v - Y_MIN) / (Y_MAX - Y_MIN)) * plotH;
  // Pixel width of one *output* sample: the resampled curve has SUBDIV vertices per
  // stored sample, so x is affine in the output index and needs no per-point lookup.
  const step = plotW / (N - 1) / SUBDIV;

  ctx.clearRect(0, 0, w, h);

  // highlighted band behind the curve, in the colour of whichever band it marks
  if (band && band[1] > band[0]) {
    const kind = bandKind === 'ab' ? 'ab' : 'pb';
    const x0 = PAD.left + (band[0] / 140) * plotW;
    const x1 = PAD.left + (band[1] / 140) * plotW;
    // globalAlpha rather than appending '33' to the hex: the canvas parses the
    // colour itself, so this survives --pb/--ab becoming rgb(), hsl() or a named
    // colour instead of silently painting an invalid fillStyle. 0.2 == 0x33/255,
    // matching the previous opacity.
    ctx.save();
    ctx.globalAlpha = 0.2;
    ctx.fillStyle = cssVar(`--${kind}`, BAND_FALLBACK[kind]);
    ctx.fillRect(x0, PAD.top, x1 - x0, plotH);
    ctx.restore();
  }

  // grid
  ctx.strokeStyle = cssVar('--line', '#2a323c');
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const v of [0, 0.25, 0.5, 0.75, 1.0]) {
    const yy = y(v);
    ctx.moveTo(PAD.left, yy);
    ctx.lineTo(PAD.left + plotW, yy);
  }
  ctx.stroke();

  // axes labels
  ctx.fillStyle = cssVar('--muted', '#8b98a6');
  ctx.font = '10px "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  // Labels placed via y() rather than PAD.top: Y_MAX is 1.05, so PAD.top sits at 1.05, not 1.0.
  ctx.fillText('1.0', PAD.left - 5, y(1.0));
  ctx.fillText('0.0', PAD.left - 5, y(0.0));

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const ghz of [2, 8, 16]) {
    const xx = PAD.left + ((ghz - FREQ_START) / (FREQ_END - FREQ_START)) * plotW;
    ctx.fillText(String(ghz), xx, PAD.top + plotH + 4);
  }

  // the curve itself, resampled along a monotone cubic through the stored samples
  const py = new Float64Array(N);
  for (let i = 0; i < N; i++) py[i] = y(curve[i]);
  const smooth = smoothCurve(py, SUBDIV);

  ctx.strokeStyle = COLOR_LINE;
  ctx.lineWidth = 1.6;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < smooth.length; i++) {
    const px = PAD.left + i * step;
    if (i === 0) ctx.moveTo(px, smooth[i]);
    else ctx.lineTo(px, smooth[i]);
  }
  ctx.stroke();
}

export function clearCurve(canvas) {
  const { ctx, w, h } = resize(canvas);
  ctx.clearRect(0, 0, w, h);
}
