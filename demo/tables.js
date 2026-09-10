// Mirrors demo/labels.py. Kept in sync by tests/tables.test.js, which asserts the
// same expected values as tests/test_labels.py.

export const GRID_N = 71;
export const FREQ_START_GHZ = 2.0;
export const FREQ_STEP_GHZ = 0.1;
export const MAX_IDX = 140;
export const NUM_FREQ = 141;

export const PB_BW_LEVELS = [0.4, 0.8, 1.4];
export const AB_BW_LEVELS = [0.7, 1.4, 2.3];

export const PARAM_KEYS = ['d', 'diff_r', 'gap_sq', 'r_sq', 'r_sq_sm', 't_sublayer', 'w_sq_sm'];

export function kToCenterIdx(k) {
  return 2 * k;
}

export function kToGhz(k) {
  return FREQ_START_GHZ + FREQ_STEP_GHZ * kToCenterIdx(k);
}

// Args are GRID coordinates (k in [0, GRID_N)), not band centre indices. This is
// the one place the JS and Python signatures intentionally differ: labels.py's
// build_label expects the caller to have applied grid_k_to_center_idx already.
export function buildLabel(kPb, pbBw, kAb, abBw) {
  const pbCenter = kToCenterIdx(kPb);
  const abCenter = kToCenterIdx(kAb);
  // Half-width in frequency-index steps: bw / FREQ_STEP_GHZ / 2. labels.py's
  // build_label ends with dtype=np.float32, so 1.4 / 0.1 / 2 = 6.999999999999999
  // narrows to exactly 7.0 there. JS doubles keep the roundoff, so we narrow
  // explicitly with Math.fround (JS's float32 cast) and keep the two in step,
  // rather than only agreeing by luck for these three bandwidth levels.
  const halfSteps = (bwGhz) => Math.fround(bwGhz / FREQ_STEP_GHZ / 2);
  const pbHalf = halfSteps(pbBw);
  const abHalf = halfSteps(abBw);
  return [pbCenter - pbHalf, pbCenter + pbHalf, abCenter - abHalf, abCenter + abHalf];
}

export function isValidLabel(label) {
  const [pbStart, pbStop, abStart, abStop] = label;
  if (pbStart < 0 || pbStop > MAX_IDX) return false;
  if (abStart < 0 || abStop > MAX_IDX) return false;
  if (pbStop <= pbStart || abStop <= abStart) return false;
  if (pbStart < abStop && abStart < pbStop) return false;
  return true;
}

export function sliceFileName(modelId, pbBw, abBw) {
  return `${modelId}_pb${pbBw.toFixed(1)}_ab${abBw.toFixed(1)}.bin`;
}
