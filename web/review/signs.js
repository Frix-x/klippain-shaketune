// From the levels and the identifiers of the results to the sign of each measurement, and to what to look at first.
// Nothing here compares a number: the core decided the levels.

/** @typedef {import('../printer/source.js').Slot} Slot */
/** @typedef {import('../printer/source.js').Measured} Measured */
/** @typedef {import('../compute/result.js').Finding} Finding */

/**
 * The signs, from the one that asks the most to the one that asks nothing
 * @typedef {'look' | 'later' | 'good' | 'none'} Sign
 */

/**
 * Something to look at: a finding of a result, or the level of the belts
 * @typedef {object} Item
 * @property {Slot} slot
 * @property {Sign} sign
 * @property {string} id identifier of the finding, or of the level
 * @property {Finding | null} finding
 */

/** @type {{[severity: string]: Sign}} */
const SIGN_OF_SEVERITY = { error: 'look', warning: 'look', info: 'later' };
/** @type {{[level: string]: Sign}} */
const SIGN_OF_BELTS_LEVEL = { acceptable: 'later', possible_problem: 'look', likely_problem: 'look', problem_detected: 'look' };
/** @type {Sign[]} */
const ORDER = ['look', 'later', 'good', 'none'];

/**
 * @param {Slot} slot
 * @param {Measured} measured
 * @returns {Item[]}
 */
export function itemsOf(slot, measured) {
  const { result } = measured;
  /** @type {Item[]} */
  const items = (result.findings ?? []).map((finding) => ({
    slot,
    sign: SIGN_OF_SEVERITY[finding.severity] ?? 'later',
    id: finding.id,
    finding,
  }));
  if (result.data.kind === 'belts') {
    const level = result.data.comparison?.score_level;
    const sign = SIGN_OF_BELTS_LEVEL[level];
    if (sign) items.push({ slot, sign, id: `belts_${level}`, finding: null });
  }
  return items.sort((first, second) => ORDER.indexOf(first.sign) - ORDER.indexOf(second.sign));
}

/**
 * The Sensor test is what knows how the accelerometer is mounted. When it says that the configuration is wrong, or
 * when it was made after the test of an axis, the axes mixed up in that test are the same cause or an old one: it is
 * not shown as a second problem
 * @param {Item} item
 * @param {{[slot in Slot]?: Measured}} results
 */
function isToldBySensor(item, results) {
  const { sensor } = results;
  const axis = results[item.slot];
  if (item.id !== 'wrong_axes_map' || !sensor || !axis) return false;
  const saysSo = (sensor.result.findings ?? []).some((finding) => finding.id === 'axes_map_differs');
  // The dates of the program are written so that a later one sorts after an earlier one
  const isNewer = sensor.date !== null && axis.date !== null && sensor.date > axis.date;
  return saysSo || isNewer;
}

/**
 * What a measurement asks to look at, among everything that was measured
 * @param {Slot} slot
 * @param {{[slot in Slot]?: Measured}} results
 * @returns {Item[]}
 */
export function openItemsOf(slot, results) {
  const measured = results[slot];
  return measured ? itemsOf(slot, measured).filter((item) => !isToldBySensor(item, results)) : [];
}

/**
 * @param {Slot} slot
 * @param {{[slot in Slot]?: Measured}} results
 * @returns {Sign}
 */
export function signOf(slot, results) {
  if (!results[slot]) return 'none';
  return openItemsOf(slot, results)[0]?.sign ?? 'good';
}

/**
 * What the measurements say together
 * @param {readonly Slot[]} slots in the order of the work
 * @param {{[slot in Slot]?: Measured}} results
 * @returns {{measured: number, look: Item[], later: Item[]}}
 */
export function review(slots, results) {
  const measured = slots.filter((slot) => results[slot]);
  const items = measured.flatMap((slot) => openItemsOf(slot, results));
  return {
    measured: measured.length,
    look: items.filter((item) => item.sign === 'look'),
    later: items.filter((item) => item.sign === 'later'),
  };
}
