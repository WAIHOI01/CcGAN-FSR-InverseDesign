import { drawCurve } from './plot.js';

const probe = new Float32Array(141);
for (let i = 0; i < 141; i++) probe[i] = 0.5 + 0.4 * Math.sin(i / 12);

for (const id of ['plot-s11', 'plot-s21', 'plot-ar']) {
  drawCurve(document.getElementById(id), probe, [40, 70]);
}
