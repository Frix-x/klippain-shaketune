// A recording or a result dropped on the page, read only. A recording is analyzed by the core of the page.

import { CoreError } from '../compute/client.js';
import { asResult, createHolder, slotOfResult } from './source.js';

/** @typedef {import('./source.js').PrinterSource} PrinterSource */
/** @typedef {import('./source.js').Failure} Failure */
/** @typedef {import('../compute/client.js').Core} Core */
/** @typedef {import('../compute/result.js').Result} Result */

// Largest file that the page reads: the longest test of a real printer is 14 MB
const LARGEST_FILE = 64 * 1024 * 1024;
// The first line of a recording of version 8 is at most 1 MiB: core/FORMAT.md
const LONGEST_LINE = 1024 * 1024;
// The recordings of versions 5 to 7 do not say their test: the start of their name does, without its separators
const KINDS_BY_NAME = /** @type {const} */ ([
  ['axesmap', 'axes_map'],
  ['belts', 'belts'],
  ['inputshaper', 'input_shaper'],
  ['staticfreq', 'static_frequency'],
  ['vibrations', 'vibrations_profile'],
]);

/**
 * The kind of test of a recording: what its first line says, else what its name says
 * @param {string} name
 * @param {Uint8Array} bytes
 */
export function kindOfRecording(name, bytes) {
  const end = bytes.subarray(0, LONGEST_LINE).indexOf(10);
  if (bytes[0] === 123 && end > 0) {
    try {
      const kind = JSON.parse(new TextDecoder().decode(bytes.subarray(0, end))).context?.test?.kind;
      if (typeof kind === 'string') return kind;
    } catch {
      // Not a first line of version 8: the name may still tell
    }
  }
  const letters = name.toLowerCase().replace(/[^a-z]/g, '');
  return KINDS_BY_NAME.find(([start]) => letters.startsWith(start))?.[1] ?? null;
}

/**
 * @param {string} name
 * @param {Uint8Array} bytes
 * @param {Core} core
 * @returns {Promise<Result>}
 */
async function read(name, bytes, core) {
  if (bytes.length > LARGEST_FILE) throw new CoreError({ code: 'too_large', values: { what: 'file' } });
  if (name.toLowerCase().endsWith('.json')) {
    /** @type {unknown} */
    let content = null;
    try {
      content = JSON.parse(new TextDecoder().decode(bytes));
    } catch {
      // Not JSON: it is no result
    }
    const result = asResult(content);
    if (!result) throw new CoreError({ code: 'not_a_result', values: {} });
    return result;
  }
  const kind = kindOfRecording(name, bytes);
  if (!kind) throw new CoreError({ code: 'unknown_test', values: {} });
  return core.analyze(bytes, { kind });
}

/**
 * @param {{name: string, arrayBuffer: () => Promise<ArrayBuffer>}} file
 * @param {Core} core
 * @returns {PrinterSource}
 */
export function createFileSource(file, core) {
  const holder = createHolder({ source: 'file', link: 'connecting', name: file.name });

  file
    .arrayBuffer()
    .then((buffer) => read(file.name, new Uint8Array(buffer), core))
    .then((result) => {
      const slot = slotOfResult(result);
      if (slot) holder.set({ link: 'ready', results: { [slot]: { result, date: null } } });
    })
    .catch((error) => {
      const failure = error instanceof CoreError ? error.failure : { code: 'unreadable_file', values: {} };
      holder.set({ link: 'ready', failure });
    });

  return {
    state: holder.state,
    listen: holder.listen,
    start() {},
    stop() {},
    restore() {},
    emergencyStop() {},
    watch() {},
    close() {},
  };
}
