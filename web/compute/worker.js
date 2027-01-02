// The core, in a worker: the page never waits for a computation. A message is `{id, call, args}`, and its answer
// `{id, result}`, `{id, failure}` for an error of the core, or `{id, crashed}` when the module cannot be used again.

/**
 * The functions of the built module that the page calls. core/crates/wasm/src/lib.rs has all of them
 * @typedef {object} Module
 * @property {() => Promise<unknown>} default loads the WebAssembly file that is beside the module
 * @property {(recording: Uint8Array, parameters: string) => string} analyze
 * @property {(motorEnergies: unknown, speeds: unknown, angles: unknown) => Float32Array} energies_map
 * @property {(result: unknown, current: unknown) => unknown} advised_filter
 */

// The address is relative to this file: the built module is served beside the page, in core/
const MODULE = new URL('../core/shaketune_wasm.js', import.meta.url).href;

/** @type {Promise<Module> | null} */
let loading = null;

function load() {
  loading ??= import(MODULE).then(async (/** @type {Module} */ module) => {
    await module.default();
    return module;
  });
  return loading;
}

/** @type {{[call: string]: (module: Module, args: any[]) => unknown}} */
const CALLS = {
  analyze: (module, [recording, parameters]) => JSON.parse(module.analyze(recording, JSON.stringify(parameters))),
  energiesMap: (module, [motorEnergies, speeds, angles]) => module.energies_map(motorEnergies, speeds, angles),
  advisedFilter: (module, [result, current]) => module.advised_filter(result, current),
};

/** An error of the core has the identifier of the error as its name, and its details in `values` */
function asFailure(/** @type {unknown} */ error) {
  const thrown = /** @type {{name?: unknown, values?: unknown} | null} */ (error);
  if (typeof thrown?.name !== 'string' || typeof thrown.values !== 'object') return null;
  return { code: thrown.name, values: thrown.values ?? {} };
}

self.addEventListener('message', async (/** @type {MessageEvent<{id: number, call: string, args: any[]}>} */ message) => {
  const { id, call, args } = message.data;
  try {
    const result = CALLS[call](await load(), args);
    self.postMessage({ id, result });
  } catch (error) {
    const failure = asFailure(error);
    self.postMessage(failure ? { id, failure } : { id, crashed: String(error) });
  }
});
