// What a plate is: one graph of a result, drawn in a box of a canvas or of a page of a report.

import { FONT } from './drawing.js';
import { writeFree } from './plot.js';

/** @typedef {import('./plot.js').Plot} Plot */
/** @typedef {import('./plot.js').Box} Box */

/**
 * @typedef {object} PlateOptions
 * @property {import('./drawing.js').Palette} palette
 * @property {'root' | 'linear' | 'db'} [scale] of the vertical axis, for the plates that have the choice
 * @property {string | null} [variant] what the plate shows, when it has several choices
 * @property {[number, number] | null} [zoom] visible part of the horizontal axis
 * @property {number | null} [cursor] place of the reading line on the horizontal axis
 * @property {boolean} [small] a picture for the list of the measurements: the curves and nothing else
 * @property {unknown} [extra] what the core computed for this plate, when it asks for something
 */

/**
 * What a plate says of what it drew, for the hand that reads and zooms it
 * @typedef {object} Drawn
 * @property {{min: number, max: number, full: [number, number], left: number, right: number} | null} axis the
 *   horizontal axis: its visible part, its whole range, and its place in pixels. Null when it cannot be zoomed
 * @property {(x: number, y: number) => number | null} [pick] for a graph without such an axis: what a point of the
 *   graph reads, in the unit of the reading line that it shares
 */

/**
 * A plate accepts a result without a newer field: what is missing is not drawn
 * @typedef {object} Plate
 * @property {string} id
 * @property {string | null} axis what its horizontal axis measures. Plates with the same one share zoom and reading
 * @property {(context: CanvasRenderingContext2D, box: Box, result: any, options: PlateOptions) => Drawn} draw
 */

/**
 * The visible part of an axis: the zoom when it is inside the whole range
 * @param {[number, number]} full
 * @param {[number, number] | null | undefined} zoom
 */
export function visibleRange([min, max], zoom) {
  if (!zoom || zoom[0] >= max || zoom[1] <= min) return { min, max };
  return { min: Math.max(min, zoom[0]), max: Math.min(max, zoom[1]) };
}

/**
 * @param {Plot} plot
 * @param {[number, number]} full
 * @returns {Drawn}
 */
export const drawnAxis = (plot, full) => ({ axis: { min: plot.x.min, max: plot.x.max, full, left: plot.left, right: plot.right } });

/** The end of a grid of a result */
export const endOf = (/** @type {{start: number, step: number, len: number}} */ grid) => grid.start + (grid.len - 1) * grid.step;

/**
 * The names of the curves, at the top right of a graph
 * @param {Plot} plot
 * @param {{words: string, colour: string}[]} entries
 */
export function drawLegend(plot, entries) {
  if (plot.small) return;
  const { context } = plot;
  let right = plot.right - 4;
  for (const { words, colour } of [...entries].reverse()) {
    context.font = `560 ${FONT.axis}px ${FONT.family}`;
    const width = context.measureText(words).width;
    // A name that would be written on the title of the axis is left out, with its mark
    const hasRoom = writeFree(plot, words, right, plot.top - 8, { align: 'right', colour: plot.palette.text, weight: 560 });
    if (!hasRoom) break;
    plot.taken.push([right - width - 20, plot.top - 8 - FONT.axis, right - width, plot.top - 5]);
    context.fillStyle = colour;
    context.fillRect(right - width - 16, plot.top - 13, 11, 2.5);
    right -= width + 30;
  }
}
