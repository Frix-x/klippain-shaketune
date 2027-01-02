// What a user wants from the printer, in the order of the work, and the measurements that serve each goal. The sign
// of a goal is never better than the sign of one of its measurements.

import { openItemsOf, signOf } from './signs.js';

/** @typedef {import('../printer/source.js').Slot} Slot */
/** @typedef {import('../printer/source.js').Measured} Measured */
/** @typedef {import('./signs.js').Sign} Sign */

/**
 * The goals, and the measurements of each one in the order that they are made. The last one only plays with what
 * the other ones measured
 */
export const GOALS = /** @type {const} */ ({
  sensor: ['sensor'],
  belts: ['belts'],
  ringing: ['x', 'y'],
  lines: ['motors'],
  unicorns: ['x', 'y', 'motors'],
});
/** @typedef {keyof typeof GOALS} Goal */

export const GOAL_ORDER = /** @type {Goal[]} */ (Object.keys(GOALS));
/** @type {Sign[]} */
const WORST_FIRST = ['look', 'later', 'none', 'good'];

/**
 * @param {string | null} name
 * @returns {name is Goal}
 */
export const isGoal = (name) => name !== null && name in GOALS;

/**
 * The goal that a stop of the page serves. A tool, as the held frequency, serves none
 * @param {string} stop
 * @returns {Goal | null}
 */
export function goalOf(stop) {
  if (stop === 'part') return 'unicorns';
  return GOAL_ORDER.find((goal) => goal !== 'unicorns' && GOALS[goal].some((slot) => slot === stop)) ?? null;
}

/**
 * @param {Goal} goal
 * @param {{[slot in Slot]?: Measured}} results
 * @returns {Sign}
 */
export function goalSign(goal, results) {
  const signs = GOALS[goal].map((slot) => signOf(slot, results));
  return WORST_FIRST.find((sign) => signs.includes(sign)) ?? 'none';
}

/**
 * The stop that an opened goal shows: its first measurement that is missing, else the first one that asks to be
 * looked at, else its first one
 * @param {Goal} goal
 * @param {{[slot in Slot]?: Measured}} results
 * @returns {Slot}
 */
export function stopOf(goal, results) {
  const slots = GOALS[goal];
  return slots.find((slot) => !results[slot]) ?? slots.find((slot) => openItemsOf(slot, results).length > 0) ?? slots[0];
}
