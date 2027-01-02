// The two belts: their spectra on each other, and the difference between them in a strip below.

import { t } from '../../text.js';
import { HEADROOM, LINE, STRIP } from '../drawing.js';
import { drawLegend, drawnAxis, endOf, visibleRange } from '../plate.js';
import { clipped, createPlot, curveOf, drawCursor, drawCurve, drawHorizontal, drawMark, drawXAxis, drawYAxis, highestIn, partOf, powerOfTen, toX, toY, valueAt, writeFree } from '../plot.js';

/** The two curves of the test, with the colour and the name of each belt */
function beltCurves(/** @type {any} */ data, /** @type {import('../drawing.js').Palette} */ palette) {
  const colours = [palette.first, palette.second];
  return (data.belts ?? []).slice(0, 2).map((/** @type {any} */ belt, /** @type {number} */ index) => ({
    curve: curveOf(data.freqs, belt.psd),
    colour: colours[index],
    name: String(belt.belt).toUpperCase(),
    peaks: belt.peaks ?? [],
  }));
}

/** @type {import('../plate.js').Plate} */
export const belts = {
  id: 'belts',
  axis: 'frequency',
  draw(context, box, result, options) {
    const { data } = result;
    const { palette } = options;
    /** @type {[number, number]} */
    const full = [0, endOf(data.freqs)];
    const x = { ...visibleRange(full, options.zoom), unit: t('graph.hz') };
    const curves = beltCurves(data, palette);
    const highest = highestIn(curves.map((belt) => belt.curve), x) || 1;
    const y = { min: 0, max: highest * HEADROOM, scale: options.scale ?? 'root', label: t('graph.power'), unit: t('graph.power_unit') };
    const whole = createPlot(context, box, { x, y, palette, small: options.small });
    const hasStrip = !options.small && curves.length === 2 && whole.bottom - whole.top >= STRIP.least;
    const split = whole.bottom - (whole.bottom - whole.top) * STRIP.part;
    const plot = hasStrip ? partOf(whole, whole.top, split - 26, y) : whole;

    drawXAxis(plot, { labels: !hasStrip });
    drawYAxis(plot);
    for (const belt of curves) drawCurve(plot, belt.curve, { colour: belt.colour, width: LINE.strong, glow: true });
    for (const belt of curves) {
      for (const index of belt.peaks) {
        const freq = data.freqs.start + index * data.freqs.step;
        drawMark(plot, freq, belt.curve.values[index], `${belt.name} ${freq.toFixed(1)}`, { colour: belt.colour });
      }
    }
    drawLegend(plot, curves.map((belt) => ({ words: t('graph.belt', { name: belt.name }), colour: belt.colour })));
    if (hasStrip) drawDifference(partOf(whole, split, whole.bottom, { min: -1, max: 1 }), curves, highest);

    const place = options.cursor;
    if (place !== null && place !== undefined) {
      drawCursor(plot, place, { words: `${place.toFixed(1)} ${t('graph.hz')}`, values: curves.map((belt) => valueAt(belt.curve, place)) });
    }
    return drawnAxis(whole, full);
  },
};

/**
 * The first belt minus the second one, as a part of the highest point. Colour on one side only: the belts do not have
 * the same strength. Colour on both sides of a peak: they do not have the same frequency
 * @param {import('../plot.js').Plot} plot
 * @param {ReturnType<typeof beltCurves>} curves
 * @param {number} highest
 */
function drawDifference(plot, [first, second], highest) {
  const { context, palette } = plot;
  const values = Array.from(first.curve.values, (value, index) => (value - second.curve.values[index]) / highest);
  const largest = Math.max(0.05, ...values.map(Math.abs));
  const strip = { ...plot, y: { min: -largest, max: largest } };
  const difference = { ...first.curve, values };
  drawXAxis(strip);
  const zero = toY(strip, 0);
  for (const [colour, top, bottom] of /** @type {[string, number, number][]} */ ([
    [first.colour, strip.top, zero],
    [second.colour, zero, strip.bottom],
  ])) {
    // Each side of the zero line has the colour of the belt that is stronger there
    context.save();
    context.beginPath();
    context.rect(strip.left, top, strip.right - strip.left, bottom - top);
    context.clip();
    clipped(strip, () => {
      context.beginPath();
      context.moveTo(toX(strip, strip.x.min), zero);
      for (let pixel = strip.left; pixel <= strip.right; pixel++) {
        const place = strip.x.min + ((pixel - strip.left) / (strip.right - strip.left)) * (strip.x.max - strip.x.min);
        context.lineTo(pixel, toY(strip, valueAt(difference, place)));
      }
      context.lineTo(strip.right, zero);
      context.closePath();
      context.globalAlpha = 0.75;
      context.fillStyle = colour;
      context.fill();
      context.globalAlpha = 1;
    });
    context.restore();
  }
  drawHorizontal(strip, zero, palette.text);
  writeFree(strip, t('graph.belts_difference'), strip.left, strip.top - 8, { colour: palette.faint, needed: true });
  writeFree(strip, t('graph.stronger', { name: first.name }), strip.right - 4, strip.top + 12, { align: 'right', colour: first.colour });
  writeFree(strip, t('graph.stronger', { name: second.name }), strip.right - 4, strip.bottom - 6, { align: 'right', colour: second.colour });
}

/** One belt against the other: two belts that match give a line along the diagonal, inside the accepted zone */
/** @type {import('../plate.js').Plate} */
export const beltsCross = {
  id: 'belts_cross',
  axis: 'frequency',
  draw(context, box, result, options) {
    const { data } = result;
    const { palette } = options;
    const [first, second] = beltCurves(data, palette);
    if (!first || !second) return { axis: null };
    const highest = highestIn([first.curve, second.curve], { min: -Infinity, max: Infinity }) * HEADROOM || 1;
    // Both axes are written with the same power of ten, which is said once in their names
    const power = Math.floor(Math.log10(highest));
    const format = (/** @type {number} */ value) => String(+(value / 10 ** power).toFixed(3));
    const name = (/** @type {string} */ belt) => t('graph.belt_power', { name: belt, power: powerOfTen(power) });
    const plot = createPlot(context, box, { x: { min: 0, max: highest }, y: { min: 0, max: highest, label: name(second.name) }, palette });
    drawXAxis(plot, { format });
    drawYAxis(plot, { format });
    writeFree(plot, name(first.name), plot.right, plot.bottom - 8, { align: 'right', colour: palette.faint });
    const zone = data.comparison?.good_zone;
    clipped(plot, () => {
      if (zone) {
        // The limit of the accepted values is the diagonal raised by `height * exp(-x / decay)`, on both of its sides
        const limit = (/** @type {number} */ value) => value + zone.height * Math.exp(-value / zone.decay);
        const steps = Array.from({ length: 101 }, (_, index) => (highest * index) / 100);
        context.beginPath();
        steps.forEach((value, index) => context[index ? 'lineTo' : 'moveTo'](toX(plot, value), toY(plot, limit(value))));
        [...steps].reverse().forEach((value) => context.lineTo(toX(plot, limit(value)), toY(plot, value)));
        context.lineTo(toX(plot, 0), toY(plot, 0));
        context.closePath();
        context.globalAlpha = 0.1;
        context.fillStyle = palette.text;
        context.fill();
        context.globalAlpha = 1;
      }
      context.beginPath();
      context.moveTo(toX(plot, 0), toY(plot, 0));
      context.lineTo(toX(plot, highest), toY(plot, highest));
      context.strokeStyle = palette.faint;
      context.setLineDash([3, 4]);
      context.stroke();
      context.setLineDash([]);
      context.beginPath();
      Array.from(first.curve.values, (value, index) => context[index ? 'lineTo' : 'moveTo'](toX(plot, value), toY(plot, second.curve.values[index])));
      context.strokeStyle = palette.both;
      context.lineWidth = LINE.strong;
      context.lineJoin = 'round';
      context.stroke();
    });
    for (const pair of data.paired_peaks ?? []) {
      const [indexA, indexB] = pair.positions;
      const freq = data.freqs.start + indexA * data.freqs.step;
      const x = toX(plot, first.curve.values[indexA]);
      const y = toY(plot, second.curve.values[indexB]);
      context.beginPath();
      context.arc(x, y, 3.5, 0, 2 * Math.PI);
      context.fillStyle = palette.text;
      context.fill();
      writeFree(plot, `${freq.toFixed(1)} ${t('graph.hz')}`, x - 9, y - 7, { align: 'right', colour: palette.text, weight: 560, halo: true });
    }
    // The frequency that the graph above reads, on this one
    const frequencyAt = (/** @type {number} */ index) => data.freqs.start + index * data.freqs.step;
    const read = options.cursor;
    if (read !== null && read !== undefined) {
      const index = Math.max(0, Math.min(first.curve.values.length - 1, Math.round((read - data.freqs.start) / data.freqs.step)));
      const [x, y] = [toX(plot, first.curve.values[index]), toY(plot, second.curve.values[index])];
      context.beginPath();
      context.arc(x, y, 6, 0, 2 * Math.PI);
      context.strokeStyle = palette.text;
      context.lineWidth = LINE.strong;
      context.stroke();
      writeFree(plot, `${frequencyAt(index).toFixed(1)} ${t('graph.hz')}`, x + 11, y + 4, { colour: palette.text, weight: 640, needed: true });
    }
    // The point of the curve that is the nearest to the hand gives its frequency
    const pick = (/** @type {number} */ x, /** @type {number} */ y) => {
      let [nearest, least] = [0, Infinity];
      Array.from(first.curve.values, (value, index) => {
        const distance = (toX(plot, value) - x) ** 2 + (toY(plot, second.curve.values[index]) - y) ** 2;
        if (distance < least) [nearest, least] = [index, distance];
      });
      return frequencyAt(nearest);
    };
    if (zone) writeFree(plot, t('graph.accepted_zone'), plot.left + 10, plot.top + 16, { colour: palette.faint });
    return { axis: null, pick };
  },
};
