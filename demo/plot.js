// Minimal Canvas line plot for a single 141-point curve over 2.0-16.0 GHz.

const FREQ_START = 2.0;
const FREQ_END = 16.0;
const N = 141;

const PAD = { top: 14, right: 10, bottom: 20, left: 34 };
const Y_MIN = 0.0;
const Y_MAX = 1.05;

const COLOR_LINE = '#4f9cf9';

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

/**
 * @param {HTMLCanvasElement} canvas
 * @param {Float32Array} curve   141 values in [0, 1]
 * @param {[number, number]|null} band  frequency-index range to highlight
 */
export function drawCurve(canvas, curve, band) {
  const { ctx, w, h } = resize(canvas);
  const plotW = w - PAD.left - PAD.right;
  const plotH = h - PAD.top - PAD.bottom;

  const x = (i) => PAD.left + (i / (N - 1)) * plotW;
  const y = (v) => PAD.top + (1 - (v - Y_MIN) / (Y_MAX - Y_MIN)) * plotH;

  ctx.clearRect(0, 0, w, h);

  // highlighted band behind the curve
  if (band && band[1] > band[0]) {
    ctx.fillStyle = cssVar('--pb', '#2d7ff9') + '33';
    const x0 = PAD.left + (band[0] / 140) * plotW;
    const x1 = PAD.left + (band[1] / 140) * plotW;
    ctx.fillRect(x0, PAD.top, x1 - x0, plotH);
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

  // the curve itself
  ctx.strokeStyle = COLOR_LINE;
  ctx.lineWidth = 1.6;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < N; i++) {
    const px = x(i);
    const py = y(curve[i]);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
}

export function clearCurve(canvas) {
  const { ctx, w, h } = resize(canvas);
  ctx.clearRect(0, 0, w, h);
}
