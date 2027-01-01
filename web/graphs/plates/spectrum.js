// The test of an axis: the strength of the vibration at each frequency, its peaks, and what the advised input
// shaper leaves.

import { t } from '../../text.js';
import { HEADROOM, LINE, QUIET_ALPHA } from '../drawing.js';
import { drawLegend, drawnAxis, endOf, visibleRange } from '../plate.js';
import { createPlot, curveOf, drawCursor, drawCurve, drawHorizontal, drawMark, drawXAxis, drawYAxis, highestIn, toY, valueAt, writeFree } from '../plot.js';

/** The curve of the whole test, or the three axes of the accelerometer */
export const SPECTRUM_VARIANTS = /** @type {const} */ (['sum', 'axes']);

/** The input shaper that the core advises, with what it leaves of the spectrum */
export function advisedShaper(/** @type {any} */ data) {
  const advice = data.recommendations?.find((/** @type {any} */ one) => one.purpose === 'best') ?? data.recommendations?.[0];
  return data.shapers?.find((/** @type {any} */ shaper) => shaper.name === advice?.shaper) ?? null;
}

/**
 * The frequency of the main peak, as exactly as the core knows it: the one written on the graph. A result of before
 * the exact peaks only has the resonance of the shaper calculation
 */
export function mainFrequency(/** @type {any} */ data) {
  return data.effect_peaks?.[data.main_peak ?? 0]?.freq ?? data.main_resonance;
}

/** @type {import('../plate.js').Plate} */
export const spectrum = {
  id: 'spectrum',
  axis: 'frequency',
  draw(context, box, result, options) {
    const { data } = result;
    const { palette } = options;
    /** @type {[number, number]} */
    const full = [0, endOf(data.freqs)];
    const ownColour = data.subject?.value === 'y' ? palette.second : palette.first;
    const sum = { curve: curveOf(data.freqs, data.psd_sum), colour: ownColour };
    const axes = [
      { curve: curveOf(data.freqs, data.psd_x), colour: palette.first, words: t('graph.sensor_axis', { axis: 'x' }) },
      { curve: curveOf(data.freqs, data.psd_y), colour: palette.second, words: t('graph.sensor_axis', { axis: 'y' }) },
      { curve: curveOf(data.freqs, data.psd_z), colour: palette.third, words: t('graph.sensor_axis', { axis: 'z' }) },
    ];
    const showsAxes = options.variant === 'axes' && !options.small;
    const shaper = advisedShaper(data);
    const x = visibleRange(full, options.zoom);
    const top = (highestIn(showsAxes ? axes.map((axis) => axis.curve) : [sum.curve], x) || 1) * HEADROOM;
    const y = { min: 0, max: top, scale: options.scale ?? 'root', label: t('graph.power'), unit: t('graph.power_unit') };
    const plot = createPlot(context, box, { x: { ...x, unit: t('graph.hz') }, y, palette, small: options.small });
    drawXAxis(plot);
    drawYAxis(plot);

    if (showsAxes) {
      for (const axis of axes) drawCurve(plot, axis.curve, { colour: axis.colour, glow: true });
      drawLegend(plot, axes);
    } else {
      drawCurve(plot, sum.curve, { colour: sum.colour, width: LINE.strong, glow: true, area: true });
      if (shaper?.filtered_psd) {
        const filtered = curveOf(data.freqs, shaper.filtered_psd);
        drawCurve(plot, filtered, { colour: palette.text, area: true, alpha: options.small ? QUIET_ALPHA : 1 });
        drawLegend(plot, [{ words: t('graph.with_shaper', { name: shaper.name.toUpperCase() }), colour: palette.text }]);
      }
      drawLimits(plot, data);
      drawPeaks(plot, result, sum.curve);
    }
    const shown = showsAxes ? axes.map((axis) => axis.curve) : [sum.curve];
    const place = options.cursor;
    if (place !== null && place !== undefined) {
      drawCursor(plot, place, { words: `${place.toFixed(1)} ${t('graph.hz')}`, values: shown.map((curve) => valueAt(curve, place)) });
    }
    return drawnAxis(plot, full);
  },
};

/** The two limits of the analysis: a peak counts for the input shaper above the first one, and is ignored under the second */
function drawLimits(/** @type {import('../plot.js').Plot} */ plot, /** @type {any} */ data) {
  if (plot.small) return;
  for (const [limit, words] of [
    [data.effect_threshold, t('graph.counts_above')],
    [data.detection_threshold, t('graph.ignored_below')],
  ]) {
    if (typeof limit !== 'number' || limit > plot.y.max) continue;
    drawHorizontal(plot, toY(plot, limit), plot.palette.faint, [2, 4]);
    writeFree(plot, words, plot.right - 4, toY(plot, limit) - 5, { align: 'right', colour: plot.palette.faint });
  }
}

/** A dot on each peak that counts, with its frequency. A peak that a finding points at has the colour of the signs */
function drawPeaks(/** @type {import('../plot.js').Plot} */ plot, /** @type {any} */ result, /** @type {import('../plot.js').Curve} */ curve) {
  const marks = (result.findings ?? []).flatMap((/** @type {any} */ finding) => finding.marks ?? []).filter((/** @type {any} */ mark) => mark.panel === 'spectrum');
  for (const [index, peak] of (result.data.effect_peaks ?? []).entries()) {
    const isFlagged = index !== (result.data.main_peak ?? 0) && marks.some((/** @type {any} */ mark) => peak.freq >= mark.from - 0.5 && peak.freq <= mark.to + 0.5);
    const words = `${peak.freq.toFixed(1)} ${t('graph.hz')}`;
    drawMark(plot, peak.freq, valueAt(curve, peak.freq), words, { colour: isFlagged ? plot.palette.mark : plot.palette.text, strong: true });
  }
}
