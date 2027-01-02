// A test that runs, from the events of the program. core/crates/runner/src/events.rs describes them; the fields that
// the page relies on are typed here, and nowhere else.

/** @typedef {import('./source.js').Slot} Slot */
/** @typedef {import('./source.js').Failure} Failure */

/**
 * @typedef {'starting' | 'reading' | 'checking' | 'preparing' | 'measuring' | 'restoring' | 'restored'
 *   | 'nothing_to_restore' | 'analyzing' | 'done'} Step `starting` is the page's own: nothing came yet
 */

/**
 * An event of the program, with the fields that the page reads. Unknown events and fields are ignored
 * @typedef {object} ProgramEvent
 * @property {string} event
 * @property {Step} [step] of `status`
 * @property {number} [seconds] of `hello`: time that the test takes, about
 * @property {number} [stop_seconds] of `hello`: longest time between a stop and the rest of the toolhead
 * @property {number} [index] of `measurement`, from 1
 * @property {number} [count] of `measurement`
 * @property {{type: string, value?: unknown}} [subject] of `measurement`: what is measured
 * @property {string} [code] of `error` and `warning`
 * @property {{[name: string]: unknown}} [values] of `error`
 * @property {string} [path] of `result`
 * @property {Frame} [frame] of `frame`
 * @property {number} [exit_code] of `end`, the event that the component adds once the program is gone
 */

/**
 * The spectrum of a measurement so far, as core/crates/core/src/live.rs gives it about three times per second
 * @typedef {object} Frame
 * @property {string} measurement
 * @property {{type: string, value?: unknown}} [subject]
 * @property {number} seconds duration recorded so far
 * @property {{start: number, step: number, len: number}} freqs
 * @property {number[]} psd
 */

/**
 * What is drawn during a test: the spectrum of the measurement that is made, the one of the belt that was measured
 * before it, and the highest value seen, so that the scale only grows
 * @typedef {{now: Frame, before: Frame | null, highest: number}} Live
 */

/**
 * @typedef {object} Run
 * @property {string | null} id null until the start is accepted
 * @property {Slot | null} slot the test that runs. Null when the program only puts the printer back
 * @property {import('./source.js').Test | null} test the values of the test
 * @property {{type: string, value?: unknown} | null} subject what is measured now: an axis, a belt, a speed
 * @property {Live | null} live the last frame, when the page asked for them
 * @property {Failure | null} failure why the program failed. It still runs until its end is told
 * @property {Step} step
 * @property {number | null} seconds
 * @property {number | null} stopSeconds
 * @property {number | null} helloAt clock of the page, in ms, when the program said how long the test takes
 * @property {{index: number, count: number} | null} measurement
 * @property {boolean} changed the program changed settings of the printer
 * @property {boolean} restored and it put them back
 * @property {boolean} stopping the user asked to stop
 * @property {string | null} resultPath
 */

/**
 * @typedef {object} RunEnd
 * @property {Slot | null} slot null for a program that only put the printer back
 * @property {Failure | null} failure null when the test gave its result
 * @property {boolean} restored false when the printer still has settings of the test
 * @property {string | null} resultPath
 */

/**
 * @param {Slot | null} slot
 * @param {string | null} [id]
 * @param {import('./source.js').Test | null} [test]
 * @returns {Run}
 */
export function startRun(slot, id = null, test = null) {
  return {
    id,
    slot,
    test,
    step: 'starting',
    seconds: null,
    stopSeconds: null,
    helloAt: null,
    measurement: null,
    subject: null,
    live: null,
    failure: null,
    changed: false,
    restored: false,
    stopping: false,
    resultPath: null,
  };
}

/**
 * The run after an event, and how it ended when this event is `end`, its last one
 * @param {Run} run
 * @param {ProgramEvent} event
 * @param {number} now clock of the page, in ms
 * @returns {{run: Run, end: RunEnd | null}}
 */
export function applyEvent(run, event, now) {
  switch (event.event) {
    case 'status': {
      const step = event.step ?? run.step;
      const next = {
        ...run,
        step,
        changed: run.changed || step === 'preparing',
        restored: run.restored || step === 'restored',
      };
      return { run: next, end: null };
    }
    case 'hello':
      return {
        run: { ...run, seconds: event.seconds ?? null, stopSeconds: event.stop_seconds ?? null, helloAt: now },
        end: null,
      };
    case 'measurement':
      return { run: { ...run, subject: event.subject ?? null, measurement: { index: event.index ?? 1, count: event.count ?? 1 } }, end: null };
    case 'frame':
      // A frame that is not a spectrum, as an older program could send, is ignored
      return { run: Array.isArray(event.frame?.psd) ? { ...run, live: nextLive(run.live, event.frame) } : run, end: null };
    case 'result':
      return { run: { ...run, resultPath: event.path ?? null }, end: null };
    case 'error':
      return { run: { ...run, failure: { code: event.code ?? 'unknown', values: event.values ?? {} } }, end: null };
    case 'end':
      // The program is gone: another one can start. One that said nothing of its failure still failed
      return { run, end: endOf(run, run.failure ?? (event.exit_code ? { code: 'program_ended', values: { exit_code: event.exit_code } } : null)) };
    default:
      return { run, end: null };
  }
}

/**
 * @param {Live | null} live
 * @param {Frame} frame
 * @returns {Live}
 */
function nextLive(live, frame) {
  const isNext = live !== null && live.now.measurement !== frame.measurement;
  // The first belt stays on the graph while the second one is measured. Any other measurement starts a new curve
  const before = isNext ? (frame.subject?.type === 'belt' ? live.now : null) : (live?.before ?? null);
  const highest = frame.psd.reduce((most, value) => Math.max(most, value), live?.highest ?? 0);
  return { now: frame, before, highest };
}

/**
 * @param {Run} run
 * @param {Failure | null} failure
 * @returns {RunEnd}
 */
export function endOf(run, failure) {
  return { slot: run.slot, failure, restored: !run.changed || run.restored, resultPath: run.resultPath };
}

/**
 * Part of the test that is done, from 0 to 1, and the seconds left. Null before the program said how long it takes
 * @param {Run} run
 * @param {number} now clock of the page, in ms
 * @returns {{part: number, left: number} | null}
 */
export function progress(run, now) {
  if (run.seconds === null || run.helloAt === null) return null;
  const elapsed = (now - run.helloAt) / 1000;
  const left = Math.max(0, run.seconds - elapsed);
  return { part: Math.min(1, elapsed / run.seconds), left };
}

/**
 * The frequency that a sweep shakes at now: its first frequency, and its pace for the time recorded so far. Null for
 * a test that is not a sweep
 * @param {Run} run
 */
export function excitedNow({ live, test }) {
  const first = test?.min_freq;
  const pace = test?.hz_per_sec;
  return live && typeof first === 'number' && typeof pace === 'number' ? first + pace * live.now.seconds : null;
}
