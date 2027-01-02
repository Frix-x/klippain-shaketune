// A test while it runs: the spectrum of the measurement so far, on the axes that its result will have.

import { t } from '../../text.js';
import { HEADROOM, LINE, QUIET_ALPHA } from '../drawing.js';
import { drawLegend, endOf } from '../plate.js';
import { createPlot, curveOf, drawCurve, drawVertical, drawXAxis, drawYAxis, toX, writeFree } from '../plot.js';

/** The colour of a measurement: the one that its curve has in its result */
function colourOf(/** @type {any} */ subject, /** @type {import('../drawing.js').Palette} */ palette) {
  if (subject?.type === 'speed') return palette.both;
  return subject?.value === 'y' || subject?.value === 'b' ? palette.second : palette.first;
}

/** The name of a curve, for the measurements that have several */
const nameOf = (/** @type {any} */ subject) => (subject?.type === 'belt' ? t('graph.belt', { name: String(subject.value).toUpperCase() }) : null);

/**
 * `result` is the live state of a run: the last frame, the belt measured before it, and the highest value seen.
 * `options.extra` is the frequency that the test shakes at now, when the page knows it
 * @type {import('../plate.js').Plate}
 */
export const live = {
  id: 'live',
  axis: null,
  draw(context, box, { now, before, highest }, options) {
    const { palette } = options;
    const x = { min: 0, max: endOf(now.freqs), unit: t('graph.hz') };
    const y = { min: 0, max: (highest || 1) * HEADROOM, scale: /** @type {const} */ ('root'), label: t('graph.power'), unit: t('graph.power_unit') };
    const plot = createPlot(context, box, { x, y, palette });
    drawXAxis(plot);
    drawYAxis(plot);
    if (before) drawCurve(plot, curveOf(before.freqs, before.psd), { colour: colourOf(before.subject, palette), alpha: QUIET_ALPHA });
    drawCurve(plot, curveOf(now.freqs, now.psd), { colour: colourOf(now.subject, palette), width: LINE.strong, glow: true, area: true });
    const names = [before, now].flatMap((frame) => (frame && nameOf(frame.subject) ? [{ words: nameOf(frame.subject) ?? '', colour: colourOf(frame.subject, palette) }] : []));
    drawLegend(plot, names);
    const excited = /** @type {number | null} */ (options.extra ?? null);
    if (excited !== null && excited > x.min && excited < x.max) {
      drawVertical(plot, toX(plot, excited), palette.faint);
      writeFree(plot, t('graph.now', { freq: excited.toFixed(0) }), toX(plot, excited) + 6, plot.top + 14, { colour: palette.muted });
    }
    return { axis: null };
  },
};
