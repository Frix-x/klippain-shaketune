// What the page shows of each measurement: its graphs, the values beside them, and the table behind them.

import { axesMap } from './axes_map.js';
import { belts } from './belts.js';
import { inputShaper } from './input_shaper.js';
import { staticFrequency } from './static_frequency.js';
import { vibrationsProfile } from './vibrations_profile.js';

/** @typedef {import('../graphs/plate.js').Plate} Plate */
/** @typedef {import('../compute/client.js').Core} Core */

/**
 * @typedef {object} Measurement
 * @property {Plate} main the graph of the centre
 * @property {readonly string[]} variants what the main graph can show. The first one is shown without a choice
 * @property {boolean} hasScale the vertical scale of the main graph can be chosen
 * @property {{plate: Plate, title: string, note: string, prepare: ((result: any, core: Core) => Promise<unknown>) | null} | null} drawer
 *   the graph of the drawer, the keys of its title and of the sentence beside it, and what the core must compute for it
 * @property {(result: any) => string} headline the one value to remember, for the list of the measurements
 * @property {(result: any) => {label: string, value: string}[]} facts the values beside the graph
 * @property {(result: any) => {title: string, columns: string[], rows: string[][]}[]} tables the values of the graph
 * @property {(result: any, core: Core) => Promise<unknown>} [prepareAdvice] what the core must decide for the advice
 * @property {(result: any, advice: any) => {words: string, lines: string | null}} advice what to do with this result:
 *   a few words, and the lines of the configuration when there are some
 * @property {(result: any, finding: string) => string | null} [lineFor] the line of the configuration that answers
 *   to a finding, when the result gives it
 */

/** @type {{[slot in import('../printer/source.js').Slot]: Measurement}} */
export const MEASUREMENTS = {
  sensor: axesMap,
  belts,
  x: inputShaper,
  y: inputShaper,
  motors: vibrationsProfile,
  hold: staticFrequency,
};
