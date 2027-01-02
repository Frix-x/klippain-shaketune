// What a printer is for the page, whatever gives it: Moonraker, a dropped file or the demonstration.

/** @typedef {import('../compute/result.js').Result} Result */
/** @typedef {import('./run.js').Run} Run */
/** @typedef {import('./run.js').RunEnd} RunEnd */

/**
 * A place of the page for the last result of one measurement
 * @typedef {'sensor' | 'belts' | 'x' | 'y' | 'motors' | 'hold'} Slot
 */

/**
 * A test as the program proposes it and takes it: its kind and every value that it needs
 * @typedef {{kind: string, axis?: string, [name: string]: unknown}} Test
 */

/**
 * What the program proposes for a slot: a test that can start, or the code of why this printer cannot run it
 * @typedef {object} Proposal
 * @property {Test} [test]
 * @property {{[parameter: string]: string}} [reasons] why each value was chosen
 * @property {number} [seconds] time that the test takes, about
 * @property {string} [unavailable]
 * @property {{[name: string]: unknown}} [values]
 */

/** @typedef {import('../compute/client.js').Failure} Failure */

/**
 * @typedef {object} Measured
 * @property {Result} result
 * @property {string | null} date as the program writes it: "20270101_205809"
 */

/**
 * @typedef {object} PrinterState
 * @property {'moonraker' | 'file' | 'demo'} source
 * @property {'connecting' | 'ready' | 'lost'} link
 * @property {string | null} name
 * @property {boolean} canStart false for a source that only reads
 * @property {boolean} hasEmergencyStop
 * @property {'reload_page' | 'restart_moonraker' | null} versions what to do when the page and the component differ
 * @property {Failure | null} blocked why no test can start now
 * @property {boolean} needsRestore a test was killed, and the printer still has its settings
 * @property {{[slot in Slot]?: Proposal}} proposals
 * @property {{[slot in Slot]?: Measured}} results
 * @property {Run | null} run the test that runs
 * @property {RunEnd | null} lastEnd how the last test ended, until the next one
 * @property {Failure | null} failure what the source could not do
 */

/**
 * @typedef {object} PrinterSource
 * @property {() => PrinterState} state
 * @property {(listener: (state: PrinterState) => void) => void} listen only one listener: the store
 * @property {(slot: Slot, changes?: {[name: string]: unknown}) => void} start
 * @property {() => void} stop
 * @property {() => void} restore
 * @property {() => void} emergencyStop
 * @property {(wanted: boolean) => void} watch ask for the spectrum of the test that runs, while it is looked at
 * @property {() => void} close
 */

/** The slots in the order of the work: the sensor first, what plays with the results last */
export const SLOTS = /** @type {const} */ (['sensor', 'belts', 'x', 'y', 'motors', 'hold']);

/** @returns {PrinterState} */
export function emptyState() {
  return {
    source: 'demo',
    link: 'connecting',
    name: null,
    canStart: false,
    hasEmergencyStop: false,
    versions: null,
    blocked: null,
    needsRestore: false,
    proposals: {},
    results: {},
    run: null,
    lastEnd: null,
    failure: null,
  };
}

/**
 * @param {string} kind
 * @param {unknown} axis "x" or "y", for the tests of one axis
 * @returns {Slot | null}
 */
function slotOf(kind, axis) {
  if (kind === 'axes_map') return 'sensor';
  if (kind === 'belts') return 'belts';
  if (kind === 'vibrations_profile') return 'motors';
  if (kind === 'static_frequency') return 'hold';
  if (kind === 'input_shaper' && (axis === 'x' || axis === 'y')) return axis;
  return null;
}

/** @param {Test} test */
export function slotOfTest(test) {
  return slotOf(test.kind, test.axis);
}

/** @param {Result} result */
export function slotOfResult(result) {
  const subject = 'subject' in result.data ? result.data.subject : null;
  return slotOf(result.data.kind, subject?.type === 'axis' ? subject.value : null);
}

/**
 * The proposals of the program by slot. The first one of a slot is kept
 * @param {unknown[]} events `proposal` events
 * @returns {{[slot in Slot]?: Proposal}}
 */
export function proposalsBySlot(events) {
  /** @type {{[slot in Slot]?: Proposal}} */
  const proposals = {};
  for (const event of events) {
    const { kind, test, reasons, seconds, unavailable, values } = /** @type {Proposal & {kind: string}} */ (event);
    // A test that cannot run has no axis: the two axes come in the order x, y
    const slot = test ? slotOfTest(test) : kind === 'input_shaper' ? (proposals.x ? 'y' : 'x') : slotOf(kind, null);
    if (slot && !proposals[slot]) proposals[slot] = { test, reasons, seconds, unavailable, values };
  }
  return proposals;
}

/**
 * A result file is only shown when it is one: its kind and its data are there
 * @param {unknown} content
 * @returns {Result | null}
 */
export function asResult(content) {
  const result = /** @type {Result | null} */ (content);
  const isResult = typeof result?.data?.kind === 'string' && typeof result.schema === 'number';
  return isResult && slotOfResult(result) ? result : null;
}

/**
 * Keeps the state of a source, and tells its listener when a part of it changes
 * @param {Partial<PrinterState>} initial
 */
export function createHolder(initial) {
  /** @type {PrinterState} */
  let state = { ...emptyState(), ...initial };
  let listener = (/** @type {PrinterState} */ _state) => {};
  return {
    state: () => state,
    /** @param {(state: PrinterState) => void} next */
    listen(next) {
      listener = next;
    },
    /** @param {Partial<PrinterState>} changes */
    set(changes) {
      state = { ...state, ...changes };
      listener(state);
    },
  };
}
