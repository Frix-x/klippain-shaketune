// Every limit that only chooses a drawing: sizes, spacings, colour scales. Nothing here can change a word, a sign or
// an advice: what decides comes from the core, in the results.

/** Room around a graph for its axes, in pixels: [top, right, bottom, left] */
export const PADDING = {
  wide: [24, 16, 28, 54],
  narrow: [22, 10, 26, 40],
  // A small picture of a graph, in the list of the measurements: the curves and nothing else
  small: [4, 0, 2, 0],
};
/** Under this width, a graph uses the narrow room */
export const NARROW_WIDTH = 520;
/** Wanted distance between two written values of an axis, in pixels */
export const TICK_SPACING = { x: 60, y: 46 };
/** Range of the decibel scale, under the highest value */
export const DECIBELS = 40;
/** Room left above the highest value of a curve, as a part of it */
export const HEADROOM = 1.18;
/** Smallest part of an axis that a zoom can show */
export const SMALLEST_ZOOM = 1 / 40;
/** Part of the visible range that one step of the wheel or of the keyboard adds or removes */
export const ZOOM_STEP = 0.2;
/** Part of the visible range that an arrow key moves the reading line by */
export const CURSOR_STEP = 1 / 100;
/** A drag shorter than this, in pixels, is a press and not a zoom */
export const SMALLEST_DRAG = 6;
/** Pixels of the canvas for one pixel of the page, at most: large screens stay fluid */
export const HIGHEST_DENSITY = 2;

export const FONT = { family: 'Anybody, sans-serif', axis: 12, label: 13, small: 11 };
export const LINE = { thin: 1, curve: 1.6, strong: 2, glow: 6 };
export const DOT = 3.5;
/** Part of the height of a graph that the strip under it takes, and the least height of a graph that has one */
export const STRIP = { part: 0.3, least: 260 };

/** The drawing of the moves of a test: part of the room that the bed takes, its cells, and its arrows */
export const MOVES = { part: 0.72, cells: 6, reach: 0.36, head: 9, dot: 6, caption: 30 };

/** The example of a simulated part: part of the room that the cube takes, its ripples, and the room of its caption */
export const EXAMPLE = { part: 0.7, waves: 6, caption: 34 };

/** Opacity of the light under a curve, at its top: it fades to nothing at the axis */
export const AREA_ALPHA = 0.55;
/** Opacity of a curve that is there for comparison */
export const QUIET_ALPHA = 0.55;

/** The inferno colour map, from the lowest level to the highest */
export const INFERNO = [
  [0, 0, 4],
  [22, 11, 57],
  [66, 10, 104],
  [106, 23, 110],
  [147, 38, 103],
  [188, 55, 84],
  [221, 81, 58],
  [243, 118, 27],
  [252, 165, 10],
  [246, 215, 70],
  [252, 255, 164],
];

/** The colours of the graphs, and the tokens of style/tokens.css that give them */
export const PALETTE_TOKENS = {
  ground: '--well',
  text: '--cream',
  muted: '--muted',
  faint: '--faint',
  line: '--line',
  minor: '--minor',
  mark: '--yellow',
  first: '--ember',
  second: '--violet',
  third: '--blue',
  both: '--pink',
};
/** @typedef {{[name in keyof typeof PALETTE_TOKENS]: string}} Palette */

/**
 * @param {{getPropertyValue: (name: string) => string}} style the computed style of an element of the page
 * @returns {Palette}
 */
export function readPalette(style) {
  const colours = Object.entries(PALETTE_TOKENS).map(([name, token]) => [name, style.getPropertyValue(token).trim()]);
  return /** @type {Palette} */ (Object.fromEntries(colours));
}

/**
 * The 256 colours of a map, as the bytes red, green, blue, opacity of each level
 * @param {number[][]} stops
 */
export function colourLevels(stops) {
  const levels = new Uint8ClampedArray(256 * 4);
  for (let level = 0; level < 256; level++) {
    const place = (level / 255) * (stops.length - 1);
    const index = Math.min(stops.length - 2, Math.floor(place));
    for (let channel = 0; channel < 3; channel++) {
      levels[level * 4 + channel] = stops[index][channel] + (stops[index + 1][channel] - stops[index][channel]) * (place - index);
    }
    levels[level * 4 + 3] = 255;
  }
  return levels;
}
