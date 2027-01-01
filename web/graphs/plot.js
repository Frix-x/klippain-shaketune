// A graph with exact axes: scales, grid, curves, labels and the reading line. Every plate draws with it, on a canvas
// today and on a page of a report later: it only uses the drawing calls that both have.

import { AREA_ALPHA, DECIBELS, DOT, FONT, LINE, NARROW_WIDTH, PADDING, TICK_SPACING } from './drawing.js';

/** @typedef {import('./drawing.js').Palette} Palette */
/** @typedef {{x: number, y: number, width: number, height: number}} Box */
/** @typedef {{min: number, max: number, unit?: string}} Range */
/** @typedef {Range & {scale?: 'linear' | 'root' | 'db', label?: string}} ValueRange */
/** @typedef {{start: number, step: number, values: ArrayLike<number>}} Curve values at regular places of the axis */

/**
 * @typedef {object} Plot
 * @property {CanvasRenderingContext2D} context
 * @property {Palette} palette
 * @property {number} left
 * @property {number} right
 * @property {number} top
 * @property {number} bottom
 * @property {Range} x
 * @property {ValueRange} y
 * @property {boolean} small no axes and no words
 * @property {[number, number, number, number][]} taken the boxes of the labels already written: left, top, right, bottom
 */

/**
 * @param {CanvasRenderingContext2D} context
 * @param {Box} box
 * @param {{x: Range, y: ValueRange, palette: Palette, small?: boolean}} setup
 * @returns {Plot}
 */
export function createPlot(context, box, { x, y, palette, small = false }) {
  const [top, right, bottom, left] = small ? PADDING.small : box.width < NARROW_WIDTH ? PADDING.narrow : PADDING.wide;
  return { context, palette, x, y, small, taken: [], left: box.x + left, right: box.x + box.width - right, top: box.y + top, bottom: box.y + box.height - bottom };
}

/** The same graph in another place, above or below, with another vertical axis */
export function partOf(/** @type {Plot} */ plot, /** @type {number} */ top, /** @type {number} */ bottom, /** @type {ValueRange} */ y) {
  return { ...plot, top, bottom, y };
}

/** @param {Plot} plot */
export const toX = (plot, /** @type {number} */ value) => plot.left + ((value - plot.x.min) / (plot.x.max - plot.x.min)) * (plot.right - plot.left);

/** @param {Plot} plot */
export const fromX = (plot, /** @type {number} */ pixel) => plot.x.min + ((pixel - plot.left) / (plot.right - plot.left)) * (plot.x.max - plot.x.min);

/** Part of the height of the graph that a value takes, by the scale of the axis */
function share(/** @type {ValueRange} */ { min, max, scale }, /** @type {number} */ value) {
  if (scale === 'root') return Math.sqrt(Math.max(0, value) / max);
  if (scale === 'db') return Math.max(0, 1 + (10 * Math.log10(Math.max(value, 1e-300) / max)) / DECIBELS);
  return (value - min) / (max - min);
}

/** @param {Plot} plot */
export const toY = (plot, /** @type {number} */ value) => plot.bottom - share(plot.y, value) * (plot.bottom - plot.top);

/** A round distance between two written values: 1, 2, 2.5 or 5 times a power of ten */
function roundStep(/** @type {number} */ span, /** @type {number} */ count) {
  const raw = span / Math.max(1, count);
  const power = 10 ** Math.floor(Math.log10(raw));
  return ([1, 2, 2.5, 5, 10].find((factor) => factor * power >= raw) ?? 10) * power;
}

const font = (/** @type {number} */ size, weight = 480) => `${weight} ${size}px ${FONT.family}`;
const trimmed = (/** @type {number} */ value) => String(+value.toFixed(6));

/**
 * @param {Plot} plot
 * @param {string} words
 * @param {number} x
 * @param {number} y
 * @param {{size?: number, align?: CanvasTextAlign, colour?: string, weight?: number, halo?: boolean}} [style]
 */
export function drawText(plot, words, x, y, { size = FONT.axis, align = 'left', colour = plot.palette.muted, weight = 480, halo = false } = {}) {
  const { context } = plot;
  context.font = font(size, weight);
  context.textAlign = align;
  if (halo) {
    context.strokeStyle = plot.palette.ground;
    context.lineWidth = 4;
    context.lineJoin = 'round';
    context.strokeText(words, x, y);
  }
  context.fillStyle = colour;
  context.fillText(words, x, y);
}

/**
 * Write words where no other words are, and remember their place. Words that are not `needed` are left out when the
 * place is taken: two texts are never written on each other
 * @param {Plot} plot
 * @param {string} words
 * @param {number} x
 * @param {number} y of the base line
 * @param {Parameters<typeof drawText>[4] & {needed?: boolean}} [style]
 * @returns {boolean} false when the words were left out
 */
export function writeFree(plot, words, x, y, style = {}) {
  const { size = FONT.axis, align = 'left', weight = 480, needed = false } = style;
  plot.context.font = font(size, weight);
  const width = plot.context.measureText(words).width;
  const left = align === 'right' ? x - width : align === 'center' ? x - width / 2 : x;
  const box = /** @type {[number, number, number, number]} */ ([left - 2, y - size, left + width + 2, y + 3]);
  const isFree = plot.taken.every((other) => box[0] >= other[2] || box[2] <= other[0] || box[1] >= other[3] || box[3] <= other[1]);
  if (!isFree && !needed) return false;
  plot.taken.push(box);
  drawText(plot, words, x, y, style);
  return true;
}

/** @param {Plot} plot */
export function drawVertical(plot, /** @type {number} */ x, /** @type {string} */ colour, top = plot.top, bottom = plot.bottom) {
  plot.context.fillStyle = colour;
  plot.context.fillRect(Math.round(x), top, 1, bottom - top);
}

/** @param {Plot} plot */
export function drawHorizontal(plot, /** @type {number} */ y, /** @type {string} */ colour, /** @type {number[]} */ dash = []) {
  const { context } = plot;
  context.strokeStyle = colour;
  context.lineWidth = 1;
  context.setLineDash(dash);
  context.beginPath();
  context.moveTo(plot.left, Math.round(y) + 0.5);
  context.lineTo(plot.right, Math.round(y) + 0.5);
  context.stroke();
  context.setLineDash([]);
}

/**
 * The horizontal axis: grid, small marks, and the values with the unit on the last one
 * @param {Plot} plot
 * @param {{labels?: boolean, format?: (value: number) => string}} [options] without labels for a graph that shares
 *   the axis of the one below
 */
export function drawXAxis(plot, { labels = true, format = trimmed } = {}) {
  if (plot.small) return;
  const { min, max, unit } = plot.x;
  const step = roundStep(max - min, (plot.right - plot.left) / TICK_SPACING.x);
  const minor = step / 5;
  /** @type {number[]} */
  const written = [];
  for (let index = Math.ceil(min / minor - 1e-6); index * minor <= max + 1e-9 * step; index++) {
    const value = index * minor;
    const isMain = Math.abs(value / step - Math.round(value / step)) < 1e-6;
    const x = toX(plot, value);
    drawVertical(plot, x, isMain ? plot.palette.line : plot.palette.minor);
    if (!labels) continue;
    drawVertical(plot, x, plot.palette.faint, plot.bottom, plot.bottom + (isMain ? 6 : 3));
    if (isMain) written.push(value);
  }
  // The last value carries the unit, so it is written first: a value that has no room beside it is left out
  written.reverse().forEach((value, index) => {
    const x = toX(plot, value);
    const align = x > plot.right - 18 ? 'right' : x < plot.left + 8 ? 'left' : 'center';
    writeFree(plot, index === 0 && unit ? `${format(value)} ${unit}` : format(value), x, plot.bottom + 19, { align, needed: index === 0 });
  });
  drawHorizontal(plot, plot.bottom, plot.palette.faint);
}

/** A power of ten as it is written beside the unit of an axis: ×10⁶ */
export function powerOfTen(/** @type {number} */ power) {
  return `×10${String(power).replace(/\d/g, (digit) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(digit)]).replace('-', '⁻')}`;
}

/** Values written on a vertical axis: round numbers with enough room between them */
function valueTicks(/** @type {Plot} */ plot) {
  const { min, max, scale } = plot.y;
  const height = plot.bottom - plot.top;
  if (scale === 'db') return Array.from({ length: DECIBELS / 10 + 1 }, (_, index) => max * 10 ** -index);
  if (scale !== 'root') {
    const step = roundStep(max - min, height / TICK_SPACING.y);
    const ticks = [];
    for (let index = Math.ceil(min / step - 1e-6); index * step <= max * (1 + 1e-9); index++) ticks.push(index * step);
    return ticks;
  }
  // On the root scale, the round numbers are not at regular places: the ones that have room are kept
  const power = Math.floor(Math.log10(max));
  const ticks = [0];
  for (const digit of [1, 5, 2, 3, 4, 6, 8, 7, 9]) {
    for (const exponent of [power, power - 1, power - 2]) {
      const value = digit * 10 ** exponent;
      const hasRoom = ticks.every((other) => Math.abs(toY(plot, other) - toY(plot, value)) > TICK_SPACING.y * 0.55);
      if (value <= max && hasRoom) ticks.push(value);
    }
  }
  return ticks;
}

/**
 * The vertical axis: grid and values. A large power of ten is written once, with the title
 * @param {Plot} plot
 * @param {{format?: (value: number) => string}} [options]
 */
export function drawYAxis(plot, { format } = {}) {
  if (plot.small) return;
  const { max, min, scale, unit, label } = plot.y;
  const largest = Math.max(Math.abs(max), Math.abs(min));
  const power = scale === 'db' || format || (largest < 10000 && largest >= 0.01) ? 0 : Math.floor(Math.log10(largest));
  valueTicks(plot).forEach((value, index) => {
    const y = toY(plot, value);
    drawHorizontal(plot, y, plot.palette.line);
    const words = scale === 'db' ? (index ? `−${index * 10}` : '0 dB') : format ? format(value) : trimmed(+(value / 10 ** power).toPrecision(4));
    drawText(plot, words, plot.left - 7, y + 4, { align: 'right' });
  });
  if (!label) return;
  const title = scale === 'db' ? label : `${label}${power ? `, ${powerOfTen(power)}` : unit ? ',' : ''}${unit ? ` ${unit}` : ''}`;
  writeFree(plot, title, plot.left, plot.top - 8, { colour: plot.palette.faint, needed: true });
}

/** Slope of a curve at one of its points, so that the drawn curve goes through every point and adds no peak */
function slopeAt(/** @type {ArrayLike<number>} */ values, /** @type {number} */ index) {
  if (index <= 0 || index >= values.length - 1) return 0;
  const before = values[index] - values[index - 1];
  const after = values[index + 1] - values[index];
  return before * after <= 0 ? 0 : (2 * before * after) / (before + after);
}

/**
 * The value of a curve at any place of its axis, between its measured points
 * @param {Curve} curve
 * @param {number} place
 */
export function valueAt({ start, step, values }, place) {
  const position = Math.min(values.length - 1, Math.max(0, (place - start) / step));
  const index = Math.min(values.length - 2, Math.floor(position));
  if (index < 0) return values[0] ?? 0;
  const part = position - index;
  const [square, cube] = [part * part, part * part * part];
  return (
    values[index] * (2 * cube - 3 * square + 1) +
    slopeAt(values, index) * (cube - 2 * square + part) +
    values[index + 1] * (3 * square - 2 * cube) +
    slopeAt(values, index + 1) * (cube - square)
  );
}

/**
 * The points of a curve on the screen. With more values than pixels, each column of pixels keeps its lowest and its
 * highest value, so that a narrow spike is never lost. With fewer, the curve is drawn through every measured point
 * @param {Plot} plot
 * @param {Curve} curve
 * @returns {[number, number][]}
 */
function tracePoints(plot, curve) {
  const { start, step, values } = curve;
  const from = Math.max(plot.x.min, start);
  const to = Math.min(plot.x.max, start + (values.length - 1) * step);
  const [first, last] = [Math.ceil(toX(plot, from)), Math.floor(toX(plot, to))];
  /** @type {[number, number][]} */
  const points = [[toX(plot, from), toY(plot, valueAt(curve, from))]];
  const perPixel = (plot.x.max - plot.x.min) / (plot.right - plot.left) / step;
  for (let pixel = first; pixel <= last; pixel++) {
    if (perPixel <= 1) {
      points.push([pixel, toY(plot, valueAt(curve, fromX(plot, pixel)))]);
      continue;
    }
    const begin = Math.max(0, Math.ceil((fromX(plot, pixel) - start) / step));
    const end = Math.min(values.length, Math.ceil((fromX(plot, pixel + 1) - start) / step));
    let [lowest, highest] = [begin, begin];
    for (let index = begin; index < end; index++) {
      if (values[index] < values[lowest]) lowest = index;
      if (values[index] > values[highest]) highest = index;
    }
    for (const index of lowest < highest ? [lowest, highest] : [highest, lowest]) {
      if (index < values.length) points.push([pixel + 0.5, toY(plot, values[index])]);
    }
  }
  points.push([toX(plot, to), toY(plot, valueAt(curve, to))]);
  return points;
}

/** Keep what is drawn inside the graph */
export function clipped(/** @type {Plot} */ plot, /** @type {() => void} */ draw) {
  const { context } = plot;
  context.save();
  context.beginPath();
  context.rect(plot.left, plot.top - 2, plot.right - plot.left, plot.bottom - plot.top + 3);
  context.clip();
  draw();
  context.restore();
}

/**
 * One curve. A strong one gets a soft halo
 * @param {Plot} plot
 * @param {Curve} curve
 * @param {{colour: string, width?: number, alpha?: number, dash?: number[], glow?: boolean, area?: boolean}} style
 */
export function drawCurve(plot, curve, { colour, width = LINE.curve, alpha = 1, dash = [], glow = false, area = false }) {
  const { context } = plot;
  const points = tracePoints(plot, curve);
  clipped(plot, () => {
    if (area) {
      const light = context.createLinearGradient(0, plot.top, 0, plot.bottom);
      light.addColorStop(0, colour);
      light.addColorStop(1, plot.palette.ground);
      context.beginPath();
      points.forEach(([x, y], index) => (index ? context.lineTo(x, y) : context.moveTo(x, y)));
      context.lineTo(points[points.length - 1][0], plot.bottom);
      context.lineTo(points[0][0], plot.bottom);
      context.closePath();
      context.globalAlpha = alpha * AREA_ALPHA;
      context.fillStyle = light;
      context.fill();
    }
    context.beginPath();
    points.forEach(([x, y], index) => (index ? context.lineTo(x, y) : context.moveTo(x, y)));
    context.strokeStyle = colour;
    context.lineJoin = 'round';
    if (glow) {
      context.globalAlpha = 0.16 * alpha;
      context.lineWidth = width + LINE.glow;
      context.stroke();
    }
    context.globalAlpha = alpha;
    context.lineWidth = width;
    context.setLineDash(dash);
    context.stroke();
    context.setLineDash([]);
    context.globalAlpha = 1;
  });
}

/** A band over the whole height, for a range of the horizontal axis */
export function drawBand(/** @type {Plot} */ plot, /** @type {number} */ from, /** @type {number} */ to, /** @type {string} */ colour, alpha = 0.1) {
  const [left, right] = [Math.max(plot.left, toX(plot, from)), Math.min(plot.right, toX(plot, to))];
  if (right <= left) return;
  plot.context.globalAlpha = alpha;
  plot.context.fillStyle = colour;
  plot.context.fillRect(left, plot.top, right - left, plot.bottom - plot.top);
  plot.context.globalAlpha = 1;
}

/**
 * A dot on a curve, with its words beside it when they have room
 * @param {Plot} plot
 * @param {number} place on the horizontal axis
 * @param {number} value on the vertical axis
 * @param {string} words
 * @param {{colour?: string, strong?: boolean}} [style]
 */
export function drawMark(plot, place, value, words, { colour = plot.palette.text, strong = false } = {}) {
  if (place < plot.x.min || place > plot.x.max) return;
  const { context } = plot;
  const [x, y] = [toX(plot, place), Math.max(plot.top, toY(plot, value))];
  context.beginPath();
  context.arc(x, y, plot.small ? DOT - 1.5 : DOT, 0, 2 * Math.PI);
  context.fillStyle = colour;
  context.fill();
  if (plot.small) return;
  context.strokeStyle = plot.palette.ground;
  context.lineWidth = 1.5;
  context.stroke();
  context.font = font(FONT.label, 620);
  const width = context.measureText(words).width;
  const height = FONT.label + 3;
  // Beside the dot, then above it, then further away: the first place that is free and inside the graph
  for (const [across, up] of [[10, 5], [-10 - width, 5], [8, 20], [-8 - width, 20], [-width / 2, 24], [12, 38], [-12 - width, 38]]) {
    const left = x + across;
    const top = y - up - height + 4;
    const box = /** @type {[number, number, number, number]} */ ([left - 3, top, left + width + 3, top + height]);
    const isInside = box[0] >= plot.left && box[2] <= plot.right && box[1] >= plot.top;
    const isFree = plot.taken.every((other) => box[0] > other[2] || box[2] < other[0] || box[1] > other[3] || box[3] < other[1]);
    if (!isInside || !isFree) continue;
    plot.taken.push(box);
    drawText(plot, words, left, top + height - 3, { size: FONT.label, weight: strong ? 680 : 560, colour: plot.palette.text, halo: true });
    return;
  }
}

/**
 * The reading line, with its value at the top and a dot on each curve that it crosses
 * @param {Plot} plot
 * @param {number | null | undefined} place
 * @param {{words: string, values?: number[]}} reading
 */
export function drawCursor(plot, place, { words, values = [] }) {
  if (place === null || place === undefined || place < plot.x.min || place > plot.x.max || plot.small) return;
  const { context } = plot;
  const x = toX(plot, place);
  drawVertical(plot, x, plot.palette.text);
  for (const value of values) {
    const y = toY(plot, value);
    if (y < plot.top - 3 || y > plot.bottom + 3) continue;
    context.beginPath();
    context.arc(x + 0.5, y, DOT, 0, 2 * Math.PI);
    context.fillStyle = plot.palette.text;
    context.fill();
  }
  context.font = font(FONT.axis, 640);
  const width = context.measureText(words).width + 12;
  const left = Math.min(plot.right - width, Math.max(plot.left, x - width / 2));
  context.fillStyle = plot.palette.text;
  context.beginPath();
  context.roundRect(left, plot.top - 19, width, 18, 4);
  context.fill();
  drawText(plot, words, left + 6, plot.top - 6, { weight: 640, colour: plot.palette.ground });
}

/** The highest value of some curves inside a range of their axis, so that a zoom also enlarges the small peaks */
export function highestIn(/** @type {Curve[]} */ curves, /** @type {Range} */ { min, max }) {
  let highest = 0;
  for (const { start, step, values } of curves) {
    const first = Math.max(0, Math.floor((min - start) / step));
    const last = Math.min(values.length - 1, Math.ceil((max - start) / step));
    for (let index = first; index <= last; index++) highest = Math.max(highest, values[index]);
  }
  return highest;
}

/** A curve from a grid of a result and its values */
export const curveOf = (/** @type {{start: number, step: number}} */ grid, /** @type {ArrayLike<number>} */ values) => ({ start: grid.start, step: grid.step, values });
