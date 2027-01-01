// The demonstration: a printer that does not exist, for the tests and for who has no printer at hand. It is not part
// of the product, and the page says so.
//
// demo/proposals.json is what `shaketune propose` gives for the fake host of the tests of the runner. The results of
// demo/ come from the recordings of a real Voron 2.4, analyzed with `shaketune analyze`: CONTRIBUTING.md says how.

import { applyEvent, startRun } from './run.js';
import { SLOTS, createHolder, proposalsBySlot } from './source.js';

/** @typedef {import('./source.js').PrinterSource} PrinterSource */
/** @typedef {import('./source.js').Slot} Slot */
/** @typedef {import('./source.js').Measured} Measured */
/** @typedef {import('./run.js').ProgramEvent} ProgramEvent */

/** The printers of the demonstration: what is already measured on each */
export const DEMO_CASES = /** @type {const} */ ({ empty: [], voron: SLOTS });
/** @typedef {keyof typeof DEMO_CASES} DemoCase */

const DATE = '20270101_205809';
// A played test lasts a few seconds, whatever the real one takes
const PLAYED_SECONDS = 3;
// Place of each event in a played test, from 0 to 1. Between `measuring` and `restoring`, the measurements
const BEFORE = /** @type {const} */ ([
  [0, { event: 'status', step: 'reading' }],
  [0.05, { event: 'status', step: 'checking' }],
  [0.1, { event: 'hello', seconds: PLAYED_SECONDS * 0.88, stop_seconds: 1 }],
  [0.12, { event: 'status', step: 'preparing' }],
  [0.15, { event: 'status', step: 'measuring' }],
]);
const MEASURING = [0.15, 0.85];
const AFTER = /** @type {const} */ ([
  [0.85, { event: 'status', step: 'restoring' }],
  [0.9, { event: 'status', step: 'restored' }],
  [0.92, { event: 'status', step: 'analyzing' }],
  [0.98, { event: 'status', step: 'done' }],
  [1, { event: 'end', exit_code: 0 }],
]);
const axis = (/** @type {string} */ value) => ({ type: 'axis', value });
const speed = (/** @type {number} */ angle, /** @type {number} */ value) => ({ type: 'speed', value: { angle, speed: value } });
// What each test measures, as the program says it
const MEASUREMENTS = {
  sensor: [axis('x'), axis('y'), axis('z')],
  belts: [{ type: 'belt', value: 'a' }, { type: 'belt', value: 'b' }],
  x: [axis('x')],
  y: [axis('y')],
  motors: [speed(45, 20), speed(45, 60), speed(45, 120), speed(135, 20), speed(135, 60), speed(135, 120)],
  hold: [axis('x')],
};

/**
 * @param {string} name
 * @returns {name is DemoCase}
 */
export function isDemoCase(name) {
  return name in DEMO_CASES;
}

/**
 * @param {DemoCase} demoCase
 * @param {(address: string) => Promise<any>} fetchJson reads a file of the page
 * @returns {PrinterSource}
 */
export function createDemo(demoCase, fetchJson) {
  const holder = createHolder({ source: 'demo', link: 'connecting', name: `demo.${demoCase}`, canStart: true });
  /** @type {ReturnType<typeof setTimeout>[]} */
  let timers = [];
  let closed = false;

  /** @param {Slot} slot */
  async function readResult(slot) {
    /** @type {Measured} */
    const measured = { result: await fetchJson(`printer/demo/${slot}.json`), date: DATE };
    return measured;
  }

  async function open() {
    const proposals = proposalsBySlot(await fetchJson('printer/demo/proposals.json'));
    const measured = await Promise.all(DEMO_CASES[demoCase].map(readResult));
    const results = Object.fromEntries(DEMO_CASES[demoCase].map((slot, index) => [slot, measured[index]]));
    if (!closed) holder.set({ link: 'ready', proposals, results });
  }

  /** @param {ProgramEvent} event */
  function play(event) {
    const current = holder.state().run;
    if (!current) return;
    const { run, end } = applyEvent(current, event, performance.now());
    if (!end) return holder.set({ run });
    holder.set({ run: null, lastEnd: end });
    const { slot } = end;
    if (!end.failure && slot) readResult(slot).then((result) => holder.set({ results: { ...holder.state().results, [slot]: result } }));
  }

  /** @param {readonly (readonly [number, ProgramEvent])[]} events with their place in the test, from 0 to 1 */
  function schedule(events) {
    timers = events.map(([place, event]) => setTimeout(() => play(event), place * PLAYED_SECONDS * 1000));
  }

  function cancel() {
    timers.forEach(clearTimeout);
    timers = [];
  }

  open();
  return {
    state: holder.state,
    listen: holder.listen,
    start(slot) {
      if (holder.state().run) return;
      const subjects = MEASUREMENTS[slot];
      const [from, to] = MEASURING;
      const measurements = subjects.map((subject, index) => {
        const event = { event: 'measurement', subject, index: index + 1, count: subjects.length };
        return /** @type {[number, ProgramEvent]} */ ([from + ((to - from) * index) / subjects.length, event]);
      });
      holder.set({ run: startRun(slot, 'demo'), lastEnd: null });
      schedule([...BEFORE, ...measurements, ...AFTER]);
    },
    stop() {
      const run = holder.state().run;
      if (!run || run.stopping) return;
      cancel();
      holder.set({ run: { ...run, stopping: true } });
      schedule([
        [0, { event: 'status', step: 'restoring' }],
        [0.15, { event: 'status', step: 'restored' }],
        [0.15, { event: 'error', code: 'stopped', values: {} }],
        [0.2, { event: 'end', exit_code: 1 }],
      ]);
    },
    restore() {},
    emergencyStop() {},
    close() {
      closed = true;
      cancel();
    },
  };
}
