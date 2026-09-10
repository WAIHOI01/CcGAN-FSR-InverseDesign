// Wires the controls to the precomputed slices, and reveals the FSR structure
// figure once the user confirms a curve.

import { clearCurve, drawCurve } from './plot.js';
import { getCell, hasCell, parseHeader, splitCurve } from './slice.js';
import {
  AB_BW_LEVELS,
  GRID_N,
  PARAM_KEYS,
  PB_BW_LEVELS,
  buildLabel,
  isValidLabel,
  kToGhz,
  sliceFileName,
} from './tables.js';

const PLOT_IDS = ['plot-s11', 'plot-s21', 'plot-ar'];
const FSR_PANEL_PX = 380;

// FSR structure diagram annotations. Coordinates are percentages of the figure
// box; verify them visually against figs/3_FSR.png and adjust.
const FSR_TAGS = [
  { key: 'd', x: 50, y: 16 },
  { key: 'r_sq', x: 76, y: 30 },
  { key: 'gap_sq', x: 24, y: 30 },
  { key: 't_sublayer', x: 50, y: 52 },
  { key: 'r_sq_sm', x: 76, y: 68 },
  { key: 'diff_r', x: 24, y: 68 },
  { key: 'w_sq_sm', x: 50, y: 84 },
];

const state = {
  manifest: null,
  modelId: null,
  pbBw: PB_BW_LEVELS[1],
  abBw: AB_BW_LEVELS[1],
  kPb: 20,
  kAb: 60,
  sliceBuffer: null,
  sliceKey: null,
  cell: null,
  confirmed: false,
};

const el = (id) => document.getElementById(id);

function setStatus(text, isError = false) {
  const node = el('status');
  node.textContent = text || '';
  node.classList.toggle('error', !!isError);
}

// ---------------------------------------------------------------- slice cache

async function loadSlice(modelId, pbBw, abBw) {
  const key = `${modelId}|${pbBw}|${abBw}`;
  if (state.sliceKey === key && state.sliceBuffer) return state.sliceBuffer;

  const file = sliceFileName(modelId, pbBw, abBw);
  const res = await fetch(`data/${file}`);
  if (!res.ok) throw new Error(`无法加载 ${file}（HTTP ${res.status}）`);

  const buffer = await res.arrayBuffer();
  parseHeader(buffer);                       // throws on a malformed file
  state.sliceBuffer = buffer;
  state.sliceKey = key;
  return buffer;
}

// ------------------------------------------------------------------- rendering

// A cell can be empty for two reasons: the band pair is illegal, or the slice was
// built with --limit and this column was never populated. Prefer a cell that has
// bytes; only fall back to a merely-legal one when nothing populated is reachable.
//
// This is a JOINT scan over both axes, deliberately not a two-pass coordinate
// descent. A descent that fixes one axis and scans the other gets trapped whenever
// the current row and column are both entirely invalid: with kAb pinned at an
// extreme (e.g. kAb = 70 -> abStop = 147 > 140) every kPb candidate costs Infinity
// so bestPb never moves, the mirror pass leaves bestAb stuck too, and the slider
// then sits on an invalid cell while selectCell shows the red "no data" error even
// though valid cells exist. Scoring a Manhattan distance over the whole grid sees
// them. (Do not "optimise" this back into a descent.)
function snapToData(buffer) {
  let bestPb = state.kPb;
  let bestAb = state.kAb;
  let best = Infinity;
  for (let kPb = 0; kPb < GRID_N; kPb++) {
    const dx = Math.abs(kPb - state.kPb);
    if (dx >= best) continue;                  // whole row: min cost is at least dx
    for (let kAb = 0; kAb < GRID_N; kAb++) {
      const label = buildLabel(kPb, state.pbBw, kAb, state.abBw);
      if (!isValidLabel(label)) continue;
      const dist = dx + Math.abs(kAb - state.kAb);
      if (dist >= best) continue;              // cost >= dist, cannot beat incumbent
      const c = dist + (hasCell(buffer, kPb, kAb) ? 0 : 1000);
      if (c < best) { best = c; bestPb = kPb; bestAb = kAb; }
    }
  }

  const moved = bestPb !== state.kPb || bestAb !== state.kAb;
  state.kPb = bestPb;
  state.kAb = bestAb;
  el('pb-center').value = String(bestPb);
  el('ab-center').value = String(bestAb);
  updateReadouts();
  return moved;
}

function currentLabel() {
  return buildLabel(state.kPb, state.pbBw, state.kAb, state.abBw);
}

function renderSlot(slot) {
  const label = currentLabel();
  // Slot 0/1 are S11 and S21, which the passband marks; slot 2 is AR, marked by the
  // absorption band. The kind travels with the band so the highlight is drawn in the
  // colour of the band it actually represents rather than one shared colour.
  const absorption = slot === 2;
  const band = absorption ? [label[2], label[3]] : [label[0], label[1]];

  const canvas = el(PLOT_IDS[slot]);
  if (!state.cell) {
    clearCurve(canvas);
    return;
  }
  const curves = splitCurve(state.cell.curve);
  drawCurve(canvas, curves[slot], band, absorption ? 'ab' : 'pb');
}

function renderPlots() {
  for (let i = 0; i < 3; i++) renderSlot(i);
}

function renderParams() {
  const list = el('param-list');
  list.innerHTML = '';

  for (let i = 0; i < PARAM_KEYS.length; i++) {
    const dt = document.createElement('dt');
    dt.textContent = PARAM_KEYS[i];

    const dd = document.createElement('dd');
    if (state.confirmed && state.cell) {
      dd.textContent = state.cell.params[i].toFixed(4);
    } else {
      dd.textContent = '—';
      dd.classList.add('pending');
    }

    list.append(dt, dd);
  }
}

function renderFsrTags() {
  const figure = el('fsr-figure');
  figure.querySelectorAll('.fsr-tag').forEach((n) => n.remove());

  // Bound lookup: a detached PARAM_KEYS.indexOf has no `this` and throws when
  // called as index(key) once a cell is loaded (the confirm reveal hits this).
  const index = (key) => PARAM_KEYS.indexOf(key);
  FSR_TAGS.forEach((tag, i) => {
    const node = document.createElement('div');
    node.className = 'fsr-tag';
    node.dataset.key = tag.key;
    node.style.left = `${tag.x}%`;
    node.style.top = `${tag.y}%`;
    node.textContent = state.cell
      ? `${tag.key} = ${state.cell.params[index(tag.key)].toFixed(3)}`
      : tag.key;
    figure.append(node);

    if (state.confirmed) {
      setTimeout(() => node.classList.add('show'), 120 + i * 90);
    }
  });
}

function renderConfirm() {
  const btn = el('confirm-btn');
  btn.disabled = !state.cell;
  btn.textContent = state.confirmed ? '收起结构图' : '确认此曲线';
}

function render() {
  renderPlots();
  renderParams();
  renderConfirm();
}

// -------------------------------------------------------------------- reveal

function setReveal(open) {
  state.confirmed = open;
  const panel = el('fsr-reveal');

  // The dashboard's height is NOT set here. style.css sizes it as
  // `calc(100vh - var(--fsr-h) - 128px)`, so flipping `--fsr-h` on the root
  // element is the single lever that drives it - and because `height` is a
  // transitionable property and custom-property substitution happens at
  // computed-value time, the dashboard animates over the same 420ms as the
  // panel with no JS-driven tweening. An earlier version duplicated the whole
  // formula here as an inline style; that put the header/status constant in two
  // places, and it is exactly how the stale `84px` survived in one of them.
  if (open) {
    document.documentElement.style.setProperty('--fsr-h', `${FSR_PANEL_PX}px`);
    panel.classList.add('open');
    renderFsrTags();
  } else {
    panel.classList.remove('open');
    document.documentElement.style.setProperty('--fsr-h', '0px');
  }
  render();
}

// ------------------------------------------------------------------ selection

async function selectCell({ recenter = true } = {}) {
  setStatus('正在生成…');

  let buffer;
  try {
    buffer = await loadSlice(state.modelId, state.pbBw, state.abBw);
  } catch (err) {
    setStatus(String(err.message || err), true);
    return;
  }

  const snapped = recenter ? snapToData(buffer) : (updateReadouts(), false);

  state.cell = getCell(buffer, state.kPb, state.kAb);

  if (!state.cell) {
    setStatus('该频段组合无可用数据', true);
    render();
    return;
  }

  if (state.confirmed) setReveal(true);

  const where = `通带 ${kToGhz(state.kPb).toFixed(1)} GHz · 吸收 ${kToGhz(state.kAb).toFixed(1)} GHz`;
  setStatus(snapped ? `${where}（已就近吸附到有数据的格点）` : where);

  render();
}

function updateReadouts() {
  el('pb-center-out').textContent = `${kToGhz(state.kPb).toFixed(1)} GHz`;
  el('ab-center-out').textContent = `${kToGhz(state.kAb).toFixed(1)} GHz`;
}

// ---------------------------------------------------------------- recommended

function renderRecommended() {
  const box = el('recommended');
  box.innerHTML = '';

  const key = sliceFileName(state.modelId, state.pbBw, state.abBw);
  const slice = state.manifest.slices.find((s) => s.file === key);
  if (!slice) return;

  for (const entry of slice.recommended) {
    const btn = document.createElement('button');
    btn.textContent = `${entry.pb_center_ghz}/${entry.ab_center_ghz}`;
    // Deliberately NOT the raw self-consistency score. The metric is
    // 1 - RMSE over two curves that both live in [0,1], and the scores it
    // produces are packed tight: across all 108 recommended entries they run
    // 0.8501..0.9804, and within a single slice the 1st and 3rd curated cases
    // differ by as little as 0.0008 (at most 0.0264). A four-decimal score would
    // dangle precision the metric does not have. The span is what the button
    // actually jumps to, so that is what the tooltip should say.
    const span = (center, bw) =>
      `${(center - bw / 2).toFixed(1)}–${(center + bw / 2).toFixed(1)} GHz`;
    btn.title =
      `通带 ${span(entry.pb_center_ghz, state.pbBw)}` +
      ` · 吸收 ${span(entry.ab_center_ghz, state.abBw)}`;
    btn.addEventListener('click', () => {
      state.kPb = entry.k_pb;
      state.kAb = entry.k_ab;
      el('pb-center').value = String(entry.k_pb);
      el('ab-center').value = String(entry.k_ab);
      if (state.confirmed) setReveal(false);
      selectCell({ recenter: false });
    });
    box.append(btn);
  }
}

// -------------------------------------------------------------------- startup

function fillSelect(node, values, selected, format = (v) => String(v)) {
  node.innerHTML = '';
  for (const v of values) {
    const option = document.createElement('option');
    option.value = String(v);
    option.textContent = format(v);
    if (v === selected) option.selected = true;
    node.append(option);
  }
}

function bindControls() {
  // Dragging snaps too (spec §5: 无效格吸附，不弹错误). Setting .value
  // programmatically does not re-fire 'input', so there is no feedback loop.
  el('pb-center').addEventListener('input', (e) => {
    state.kPb = Number(e.target.value);
    selectCell();
  });
  el('ab-center').addEventListener('input', (e) => {
    state.kAb = Number(e.target.value);
    selectCell();
  });

  el('pb-bw').addEventListener('change', (e) => {
    state.pbBw = Number(e.target.value);
    renderRecommended();
    selectCell();
  });
  el('ab-bw').addEventListener('change', (e) => {
    state.abBw = Number(e.target.value);
    renderRecommended();
    selectCell();
  });

  el('model-select').addEventListener('change', (e) => {
    state.modelId = e.target.value;
    state.sliceKey = null;                    // force a refetch
    renderRecommended();
    selectCell();
  });

  el('confirm-btn').addEventListener('click', () => setReveal(!state.confirmed));

  window.addEventListener('resize', () => {
    if (state.cell) renderPlots();
  });

  // setReveal() calls render() immediately, but the dashboard height animates over
  // 420ms — so at that moment getBoundingClientRect() still reports the OLD canvas
  // box. drawCurve would size the backing store to it and CSS would then stretch
  // the result, leaving the curves visibly distorted for the rest of the recording.
  // Redraw once the height transition settles.
  el('fsr-reveal').addEventListener('transitionend', (e) => {
    if (e.propertyName === 'height' && state.cell) renderPlots();
  });
}

// Pre-flight: a model whose slices are missing must not appear selectable, or the
// user picks it mid-recording and gets a blank plot. Uses HEAD against every
// (model, bw-pair) file; local server, so 36 cheap requests are fine.
async function probeAvailability() {
  const levels = [];
  for (const pb of state.manifest.pb_bw_levels) {
    for (const ab of state.manifest.ab_bw_levels) levels.push([pb, ab]);
  }

  const broken = [];
  for (const modelId of state.manifest.model_order) {
    const results = await Promise.all(
      levels.map(async ([pb, ab]) => {
        const file = sliceFileName(modelId, pb, ab);
        try {
          const res = await fetch(`data/${file}`, { method: 'HEAD' });
          return res.ok ? null : file;
        } catch {
          return file;
        }
      })
    );
    const gone = results.filter(Boolean);
    if (gone.length) {
      broken.push(modelId);
      console.warn(`[demo] 模型 ${modelId} 缺少 ${gone.length} 个切片：`, gone);
    }
  }

  if (!broken.length) return;

  for (const option of el('model-select').options) {
    if (broken.includes(option.value)) {
      option.disabled = true;
      option.textContent = `${option.textContent}（数据缺失）`;
    }
  }

  if (broken.includes(state.modelId)) {
    const fallback = state.manifest.model_order.find((m) => !broken.includes(m));
    if (fallback) {
      state.modelId = fallback;
      el('model-select').value = fallback;
    }
  }
}

async function boot() {
  try {
    const res = await fetch('data/manifest.json');
    if (!res.ok) throw new Error(`manifest.json 缺失（HTTP ${res.status}），请先运行 precompute.py`);
    state.manifest = await res.json();
  } catch (err) {
    setStatus(String(err.message || err), true);
    return;
  }

  state.modelId = state.manifest.model_order[0];
  state.pbBw = state.manifest.pb_bw_levels[1];
  state.abBw = state.manifest.ab_bw_levels[1];

  fillSelect(el('model-select'), state.manifest.model_order, state.modelId,
    (id) => state.manifest.model_labels[id] || id);
  fillSelect(el('pb-bw'), state.manifest.pb_bw_levels, state.pbBw, (v) => `${v} GHz`);
  fillSelect(el('ab-bw'), state.manifest.ab_bw_levels, state.abBw, (v) => `${v} GHz`);

  bindControls();
  await probeAvailability();
  renderRecommended();
  renderFsrTags();
  await selectCell();
}

boot();
