// The printer through Moonraker: its websocket for our component and for the state of the printer, its files for the
// results. It is the only file that knows Moonraker and the component, and every field that it relies on is typed here.

import { applyEvent, endOf, startRun } from './run.js';
import { asResult, createHolder, proposalsBySlot, slotOfResult, slotOfTest } from './source.js';

/** @typedef {import('./source.js').PrinterSource} PrinterSource */
/** @typedef {import('./source.js').PrinterState} PrinterState */
/** @typedef {import('./source.js').Failure} Failure */
/** @typedef {import('./source.js').Measured} Measured */
/** @typedef {import('./source.js').Slot} Slot */
/** @typedef {import('./source.js').Test} Test */
/** @typedef {import('./run.js').ProgramEvent} ProgramEvent */
/** @typedef {import('./run.js').Run} Run */

/**
 * Answer of `server.shaketune.propose`
 * @typedef {object} ProposeAnswer
 * @property {string} version the version of Shake&Tune that the component runs
 * @property {unknown[]} proposals `proposal` events of the program. During a test, the ones of before it
 * @property {Failure | null} error why the program gave no proposal
 * @property {Program | null} running the program that runs
 * @property {Program | null} last_run the last one that ended since Moonraker started
 * @property {boolean} needs_restore
 * @property {{results: string, recordings: string}} files folders of the printer, as paths under /server/files/
 */

/**
 * A program, for a page that arrives later: the last event of each name
 * @typedef {object} Program
 * @property {string} run
 * @property {'run' | 'restore'} command
 * @property {Test | null} test
 * @property {ProgramEvent | null} hello
 * @property {ProgramEvent | null} status
 * @property {ProgramEvent | null} measurement
 * @property {ProgramEvent | null} result
 * @property {ProgramEvent | null} error
 * @property {number | null} [elapsed] seconds since `hello`, for the program that runs
 */

/**
 * A line of history.jsonl, as core/crates/runner/src/run.rs writes it when a result exists. Its date is in UTC, and
 * `axis` is the one of a test of one axis
 * @typedef {{date: string, test: string, axis?: string | null, result?: string}} HistoryLine
 */

/**
 * What the page needs from a browser, so that the tests can give their own
 * @typedef {object} Network
 * @property {(address: string) => WebSocket} openSocket
 * @property {(address: string) => Promise<Response>} fetch
 */

// Addresses relative to the page, which the component serves at /server/shaketune/
const WEBSOCKET = '../../websocket';
const FILES = '../files/';
const MANIFEST = 'manifest.json';

const RETRY_MS = 2000;
const ANSWER_MS = 20000;
// The component sends frames for 30 s after they were asked for: they are asked again before that
const WATCH_MS = 10000;
const PRINTING_STATES = ['printing', 'paused'];
// The refusals of the component: the message of an error of Moonraker with the status 409
const REFUSALS = ['busy', 'not_built', 'no_program', 'program_changed'];

/** @param {string} path a path of the printer */
const fileName = (path) => path.slice(path.lastIndexOf('/') + 1);

/**
 * Why no test can start now, from what Moonraker says of the printer. The codes are the ones of the program
 * @param {{klippy: string, homed: string, print: string}} printer
 * @returns {Failure | null}
 */
export function blockedBy(printer) {
  if (printer.klippy !== 'ready') return { code: 'host_not_ready', values: { state: printer.klippy } };
  if (PRINTING_STATES.includes(printer.print)) return { code: 'printing', values: {} };
  if (![...'xyz'].every((axis) => printer.homed.includes(axis))) return { code: 'not_homed', values: {} };
  return null;
}

/**
 * The run of a program that the component describes
 * @param {Program} program
 * @param {number} now clock of the page, in ms
 */
export function runOf(program, now) {
  let run = startRun(program.test ? slotOfTest(program.test) : null, program.run, program.test);
  for (const event of [program.hello, program.status, program.measurement, program.result, program.error]) {
    if (event) run = applyEvent(run, event, now).run;
  }
  // The last status does not say what came before it
  const changed = run.changed || ['measuring', 'restoring', 'restored', 'analyzing', 'done'].includes(run.step);
  const restored = run.restored || ['analyzing', 'done'].includes(run.step);
  const helloAt = typeof program.elapsed === 'number' ? now - program.elapsed * 1000 : null;
  return { ...run, changed, restored, helloAt };
}

/**
 * @param {Network} network
 * @returns {PrinterSource}
 */
export function createMoonraker(network) {
  const holder = createHolder({ source: 'moonraker', link: 'connecting', canStart: true, hasEmergencyStop: true });
  /** @type {WebSocket | null} */
  let socket = null;
  /** @type {ReturnType<typeof setTimeout> | null} */
  let retry = null;
  let closed = false;
  let lastId = 0;
  /** @type {Map<number, {resolve: (value: any) => void, reject: (error: Error) => void, late: ReturnType<typeof setTimeout>}>} */
  const waiting = new Map();
  const printer = { klippy: 'startup', homed: '', print: 'standby' };
  /** @type {Failure | null} */
  let proposeError = null;
  /** @type {string | null} */
  let loadedVersion = null;
  /** @type {string | null} */
  let resultsFolder = null;
  // The runs whose end this page told already
  /** @type {Set<string>} */
  const ended = new Set();
  /** @type {ReturnType<typeof setInterval> | null} */
  let watching = null;
  /** @type {Promise<void> | null} */
  let refreshing = null;
  let mustRefreshAgain = false;

  /**
   * @param {string} method
   * @param {object} [params]
   * @returns {Promise<any>}
   */
  function call(method, params) {
    const id = ++lastId;
    const open = socket;
    return new Promise((resolve, reject) => {
      if (open?.readyState !== WebSocket.OPEN) return reject(new Error('not connected'));
      const late = setTimeout(() => waiting.delete(id) && reject(new Error('no answer')), ANSWER_MS);
      waiting.set(id, { resolve, reject, late });
      open.send(JSON.stringify({ jsonrpc: '2.0', method, params, id }));
    });
  }

  /** @param {string} address */
  async function readText(address) {
    const response = await network.fetch(address);
    if (!response.ok) throw new Error(`${address}: ${response.status}`);
    return response.text();
  }

  /**
   * @param {string} name of a file of the results folder
   * @param {string | null} date
   */
  async function readResult(name, date) {
    const result = asResult(JSON.parse(await readText(`${FILES}${resultsFolder}/${encodeURIComponent(name)}`)));
    const slot = result && slotOfResult(result);
    return result && slot ? { slot, measured: /** @type {Measured} */ ({ result, date }) } : null;
  }

  /** The result of a test, as soon as the program wrote it */
  function showResult(/** @type {string} */ path) {
    // The name of a result ends with its date: input_shaper_20270101_205809.json
    const date = /(\d{8}_\d{6})\.json$/.exec(path)?.[1] ?? null;
    readResult(fileName(path), date).then(
      (found) => found && holder.set({ results: { ...holder.state().results, [found.slot]: found.measured } }),
      () => holder.set({ failure: { code: 'result_unreadable', values: {} } }),
    );
  }

  /** The last result of each slot: the history says which files they are, and only these are read */
  async function readHistory() {
    /** @type {{[slot in Slot]?: HistoryLine}} */
    const newest = {};
    // A printer that never ran a test has no history: Moonraker is asked before a file that is not there is read
    const [root, ...folder] = String(resultsFolder).split('/');
    const listed = await call('server.files.list', { root }).catch(() => []);
    const hasHistory = listed.some((/** @type {{path: string}} */ file) => file.path === [...folder, 'history.jsonl'].join('/'));
    const text = hasHistory ? await readText(`${FILES}${resultsFolder}/history.jsonl`).catch(() => '') : '';
    for (const line of text.split('\n')) {
      try {
        /** @type {HistoryLine} */
        const entry = JSON.parse(line);
        const slot = typeof entry.result === 'string' ? slotOfTest({ kind: entry.test, axis: entry.axis ?? undefined }) : null;
        // The lines are in the order of the tests: a later one replaces an earlier one
        if (slot) newest[slot] = entry;
      } catch {
        // A line that cannot be read is skipped
      }
    }
    const read = await Promise.all(Object.values(newest).map((line) => readResult(fileName(/** @type {string} */ (line.result)), line.date).catch(() => null)));
    const results = Object.fromEntries(read.flatMap((found) => (found ? [[found.slot, found.measured]] : [])));
    // What a test gave since the page asked is newer than the history that was read
    holder.set({ results: { ...results, ...holder.state().results } });
  }

  /** The version of the files of the page, from the manifest of the release. Null in a checkout without built files */
  async function readPageVersion() {
    try {
      const response = await network.fetch(MANIFEST);
      const version = response.ok ? (await response.json()).version : null;
      return typeof version === 'string' ? version : null;
    } catch {
      return null;
    }
  }

  /**
   * What to do when the component does not run the version of the page
   * @param {string} componentVersion
   * @returns {Promise<PrinterState['versions']>}
   */
  async function compareVersions(componentVersion) {
    const filesVersion = await readPageVersion();
    loadedVersion ??= filesVersion ?? componentVersion;
    if (componentVersion === loadedVersion) return null;
    // The files of the page changed since it was loaded: this page is the old one. Else the component is
    return filesVersion === loadedVersion ? 'restart_moonraker' : 'reload_page';
  }

  function publishBlocked() {
    holder.set({ blocked: proposeError ?? blockedBy(printer) });
  }

  /** The program is gone: its end is told once, and the component is asked what can start now */
  function finish(/** @type {Run} */ run, /** @type {import('./run.js').RunEnd} */ end) {
    if (run.id) ended.add(run.id);
    // A restore that went well has nothing to tell
    holder.set({ run: null, lastEnd: run.slot || end.failure ? end : holder.state().lastEnd });
    refresh();
  }

  /** Ask the component again. A question that comes during another one is asked after it, once */
  function refresh() {
    if (refreshing) {
      mustRefreshAgain = true;
      return refreshing;
    }
    refreshing = askComponent().finally(() => {
      refreshing = null;
      if (mustRefreshAgain) {
        mustRefreshAgain = false;
        refresh();
      }
    });
    return refreshing;
  }

  /** What the component knows: what can be started, what runs, and what must be restored */
  async function askComponent() {
    /** @type {ProposeAnswer} */
    let answer;
    try {
      answer = await call('server.shaketune.propose');
    } catch (error) {
      // Moonraker answers, and refuses: it does not trust this device, or it does not have the component
      const code = /unauthorized/i.test(String(error)) ? 'not_trusted' : 'component_missing';
      if (socket?.readyState === WebSocket.OPEN) holder.set({ link: 'ready', failure: { code, values: {} } });
      return;
    }
    proposeError = answer.error;
    const isFirst = resultsFolder === null;
    resultsFolder = answer.files.results;
    const { running, last_run: last } = answer;
    const current = holder.state().run;
    const now = performance.now();
    if (running && current?.id !== running.run && !ended.has(running.run)) {
      // A program that this page did not start, or started before it was loaded
      holder.set({ run: { ...runOf(running, now), stopping: false }, lastEnd: null });
      if (running.result?.path) showResult(running.result.path);
    } else if (!running && current?.id) {
      // Its end was missed, as after a lost connection: the component remembers how it went
      const run = last?.run === current.id ? runOf(last, now) : { ...current, failure: current.failure ?? { code: 'program_ended', values: {} } };
      finish(run, endOf(run, run.failure));
    } else if (!running && !current && last?.error && !ended.has(last.run)) {
      // A page that arrives after a failure is told of it
      ended.add(last.run);
      const run = runOf(last, now);
      holder.set({ lastEnd: endOf(run, run.failure) });
    }
    holder.set({
      link: 'ready',
      failure: ['component_missing', 'not_trusted'].includes(holder.state().failure?.code ?? '') ? null : holder.state().failure,
      proposals: proposalsBySlot(answer.proposals),
      needsRestore: answer.needs_restore,
      versions: await compareVersions(answer.version),
    });
    publishBlocked();
    if (isFirst) readHistory();
  }

  /** @param {{run: string, event: ProgramEvent}} relayed */
  function receiveEvent({ run: id, event }) {
    const current = holder.state().run;
    // The events of a program that another page started: the component says what it is
    if (!current || (current.id !== null && current.id !== id)) return ended.has(id) ? undefined : refresh();
    const { run, end } = applyEvent({ ...current, id }, event, performance.now());
    if (event.event === 'result' && event.path) showResult(event.path);
    if (end) finish(run, end);
    else holder.set({ run });
  }

  /** @param {{toolhead?: {homed_axes?: string}, print_stats?: {state?: string}, webhooks?: {state?: string}}} status */
  function receiveStatus(status) {
    printer.homed = status.toolhead?.homed_axes ?? printer.homed;
    printer.print = status.print_stats?.state ?? printer.print;
    printer.klippy = status.webhooks?.state ?? printer.klippy;
    publishBlocked();
  }

  async function readPrinter() {
    const info = await call('server.info');
    printer.klippy = info.klippy_state ?? printer.klippy;
    if (printer.klippy === 'ready') {
      const objects = { toolhead: ['homed_axes'], print_stats: ['state'], webhooks: ['state'] };
      receiveStatus((await call('printer.objects.subscribe', { objects })).status ?? {});
      holder.set({ name: (await call('printer.info')).hostname ?? null });
    }
    publishBlocked();
  }

  function receive(/** @type {MessageEvent} */ message) {
    const { id, result, error, method, params } = JSON.parse(message.data);
    if (id !== undefined) {
      const answer = waiting.get(id);
      waiting.delete(id);
      clearTimeout(answer?.late);
      if (error) answer?.reject(new Error(error.message ?? 'error'));
      else answer?.resolve(result);
    } else if (method === 'notify_shaketune') receiveEvent(params[0]);
    else if (method === 'notify_status_update') receiveStatus(params[0]);
    else if (['notify_klippy_ready', 'notify_klippy_shutdown', 'notify_klippy_disconnected'].includes(method)) {
      printer.klippy = method.slice('notify_klippy_'.length);
      publishBlocked();
      if (printer.klippy === 'ready') readPrinter().catch(() => {}).then(refresh);
    }
  }

  function connect() {
    socket = network.openSocket(WEBSOCKET);
    socket.addEventListener('message', receive);
    socket.addEventListener('open', () => readPrinter().catch(() => {}).then(refresh));
    socket.addEventListener('close', () => {
      for (const answer of waiting.values()) {
        clearTimeout(answer.late);
        answer.reject(new Error('disconnected'));
      }
      waiting.clear();
      if (closed) return;
      holder.set({ link: 'lost' });
      retry = setTimeout(connect, RETRY_MS);
    });
  }

  /**
   * Start a program of the component, which answers with the identifier of its run or refuses with a code
   * @param {string} method
   * @param {Slot | null} slot
   * @param {{test: import('./source.js').Test}} [params]
   */
  function startProgram(method, slot, params) {
    if (holder.state().run) return;
    holder.set({ run: startRun(slot, null, params?.test), lastEnd: null, failure: null });
    call(method, params).then(
      (answer) => {
        const run = holder.state().run;
        if (run && run.id === null) holder.set({ run: { ...run, id: String(answer.run) } });
      },
      (error) => {
        const code = REFUSALS.find((refusal) => String(error.message).includes(refusal)) ?? 'start_refused';
        // Another page was faster: its program is followed, and nothing went wrong
        const lastEnd = code === 'busy' ? null : endOf(startRun(slot), { code, values: {} });
        holder.set({ run: null, lastEnd });
        refresh();
      },
    );
  }

  connect();
  return {
    state: holder.state,
    listen: holder.listen,
    start(slot, changes = {}) {
      const test = holder.state().proposals[slot]?.test;
      if (test) startProgram('server.shaketune.start', slot, { test: { ...test, ...changes } });
    },
    stop() {
      const run = holder.state().run;
      if (!run) return;
      holder.set({ run: { ...run, stopping: true } });
      call('server.shaketune.stop').catch(() => {});
    },
    restore: () => startProgram('server.shaketune.restore', null),
    emergencyStop() {
      call('printer.emergency_stop').catch(() => {});
    },
    watch(wanted) {
      if (wanted === (watching !== null)) return;
      if (watching) clearInterval(watching);
      const ask = () => call('server.shaketune.watch').catch(() => {});
      watching = wanted ? setInterval(ask, WATCH_MS) : null;
      if (wanted) ask();
    },
    close() {
      closed = true;
      if (watching) clearInterval(watching);
      if (retry) clearTimeout(retry);
      socket?.close();
    },
  };
}
