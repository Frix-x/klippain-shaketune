// Maps of levels, such as a spectrogram, as pictures that a graph stretches over its axes.

import { INFERNO, colourLevels } from './drawing.js';
import { toX } from './plot.js';

const COLOURS = colourLevels(INFERNO);
/** The picture of each map that was drawn, kept as long as its result is */
const pictures = new WeakMap();

/**
 * @param {object} owner the part of a result that the picture is made from
 * @param {number} width
 * @param {number} height
 * @param {(column: number, row: number) => number} levelAt from 0 to 255, for each pixel from the top left
 */
export function pictureOf(owner, width, height, levelAt) {
  const known = pictures.get(owner);
  if (known) return known;
  const picture = new OffscreenCanvas(width, height);
  const context = /** @type {OffscreenCanvasRenderingContext2D} */ (picture.getContext('2d'));
  const image = context.createImageData(width, height);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const level = Math.max(0, Math.min(255, Math.round(levelAt(column, row))));
      image.data.set(COLOURS.subarray(level * 4, level * 4 + 4), (row * width + column) * 4);
    }
  }
  context.putImageData(image, 0, 0);
  pictures.set(owner, picture);
  return picture;
}

/** The levels of a map of a result: one byte for each cell, row after row */
export function levelsOf(/** @type {{levels: string}} */ map) {
  return Uint8Array.from(atob(map.levels), (letter) => letter.charCodeAt(0));
}

/**
 * Stretch a picture over a graph. Its columns follow the horizontal axis, from `across.min` to `across.max`
 * @param {import('./plot.js').Plot} plot
 * @param {CanvasImageSource & {width: number, height: number}} picture
 * @param {{min: number, max: number}} across what the whole width of the picture covers on the horizontal axis
 */
export function drawPicture(plot, picture, across) {
  const { context } = plot;
  const [left, right] = [toX(plot, across.min), toX(plot, across.max)];
  context.save();
  context.beginPath();
  context.rect(plot.left, plot.top, plot.right - plot.left, plot.bottom - plot.top);
  context.clip();
  context.imageSmoothingEnabled = true;
  context.drawImage(picture, 0, 0, picture.width, picture.height, left, plot.top, right - left, plot.bottom - plot.top);
  context.restore();
}
