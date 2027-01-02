// The page's side of the core. Every call is a promise; the worker is created at the first call, and again after a
// crash of the module.

/** @typedef {import('./result.js').Result} Result */
/** @typedef {import('./result.js').Grid} Grid */
/**
 * A refusal or an error: a code of the program, of the core or of the page, with the values of its sentence
 * @typedef {{code: string, values: {[name: string]: unknown}}} Failure
 */

/**
 * @typedef {object} Core
 * @property {(recording: Uint8Array, parameters: {kind: string}) => Promise<Result>} analyze
 * @property {(motorEnergies: unknown, speeds: Grid, angles: Grid) => Promise<Float32Array>} energiesMap
 * @property {(result: object, current: {shaper: string, freq: number}) => Promise<{filter: {shaper: string, freq: number, damping_ratio: number | null}}>} advisedFilter
 *   the input shaper to use on an axis, from the parts of its result that `AxisResult` of the core names
 */

/** An error of the core, with its code and the values of its sentence */
export class CoreError extends Error {
  /** @param {Failure} failure */
  constructor(failure) {
    super(failure.code);
    this.failure = failure;
  }
}

/**
 * @param {() => Worker} createWorker
 * @returns {Core}
 */
export function createCore(createWorker) {
  /** @type {Worker | null} */
  let worker = null;
  let lastId = 0;
  /** @type {Map<number, {resolve: (value: any) => void, reject: (error: Error) => void}>} */
  const waiting = new Map();

  /** The module is lost: what waits fails, and the next call starts a new worker */
  function crash() {
    worker?.terminate();
    worker = null;
    for (const call of waiting.values()) call.reject(new CoreError({ code: 'core_crashed', values: {} }));
    waiting.clear();
  }

  function receive(/** @type {MessageEvent} */ message) {
    const { id, result, failure, crashed } = message.data;
    const call = waiting.get(id);
    if (crashed !== undefined) return crash();
    waiting.delete(id);
    if (failure) call?.reject(new CoreError(failure));
    else call?.resolve(result);
  }

  /**
   * @param {string} name
   * @param {unknown[]} args
   */
  function call(name, args) {
    if (!worker) {
      worker = createWorker();
      worker.addEventListener('message', receive);
      worker.addEventListener('error', crash);
    }
    const id = ++lastId;
    const target = worker;
    return new Promise((resolve, reject) => {
      waiting.set(id, { resolve, reject });
      target.postMessage({ id, call: name, args });
    });
  }

  return {
    analyze: (recording, parameters) => call('analyze', [recording, parameters]),
    energiesMap: (motorEnergies, speeds, angles) => call('energiesMap', [motorEnergies, speeds, angles]),
    advisedFilter: (result, current) => call('advisedFilter', [result, current]),
  };
}

/** The core of the page, in the worker that is beside this file */
export function createPageCore() {
  return createCore(() => new Worker(new URL('./worker.js', import.meta.url), { type: 'module' }));
}
