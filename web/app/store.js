// The state of the page, in one place. Screens read it and never change it: presses come back as actions.

/** @typedef {import('./view.js').View} View */
/** @typedef {import('./docs.js').Doc} Doc */
/** @typedef {import('../printer/source.js').PrinterState} PrinterState */
/** @typedef {import('../printer/run.js').RunEnd} RunEnd */

/**
 * @typedef {object} State
 * @property {View} view what the page shows: all of it is in the address
 * @property {PrinterState} printer what the printer is, as its source gives it
 * @property {{[id: string]: Doc | null}} docs the pages of the documentation that were read. Null: it cannot be read
 * @property {RunEnd | null} closedEnd the end of a test whose message the user closed
 * @property {{[slot: string]: {[name: string]: unknown}}} changes the values of a test that the user changed. They
 *   are gone when the page is loaded again: a value that was forgotten must not move a printer weeks later
 * @property {{axis: string, place: number} | null} kept the reading line that a click kept, on the graphs of this axis
 */

/**
 * @param {State} initial
 */
export function createStore(initial) {
  let state = initial;
  /** @type {Set<(state: State) => void>} */
  const listeners = new Set();
  return {
    get: () => state,
    /** @param {Partial<State>} changes */
    set(changes) {
      state = { ...state, ...changes };
      for (const listener of listeners) listener(state);
    },
    /** @param {(state: State) => void} listener */
    subscribe(listener) {
      listeners.add(listener);
    },
  };
}

/** @typedef {ReturnType<typeof createStore>} Store */
