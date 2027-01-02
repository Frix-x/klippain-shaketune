// What several tests need: the files of the page, its sentences, and the core as the page has it.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { setSentences } from '../text.js';

export const WEB = fileURLToPath(new URL('..', import.meta.url));
export const REPOSITORY = path.dirname(path.dirname(WEB + 'x'));
const BUILT_CORE = path.join(REPOSITORY, 'dist/wasm');

export const readJson = (file) => JSON.parse(fs.readFileSync(path.join(WEB, file), 'utf8'));
export const demoResult = (slot) => readJson(`printer/demo/${slot}.json`);
export const fixture = (name) => readJson(`tests/fixtures/${name}.json`);

export function useSentences() {
  setSentences(readJson('locales/en.json'));
}

/** Every source file of the page, relative to web/ */
export function sourceFiles(folder = '') {
  const skipped = ['node_modules', 'vendor', 'tests'];
  return fs.readdirSync(path.join(WEB, folder), { withFileTypes: true }).flatMap((entry) => {
    const name = path.join(folder, entry.name);
    if (entry.isDirectory()) return skipped.includes(entry.name) ? [] : sourceFiles(name);
    return name.endsWith('.js') ? [name] : [];
  });
}

/** The reason to skip a test that needs the built core, when it is not there */
export const needsBuiltCore = fs.existsSync(path.join(BUILT_CORE, 'shaketune_wasm.js'))
  ? false
  : 'the core is not built: python3 tools/dist.py --wasm';

/** The core without its worker, with the calls of compute/client.js */
export async function loadCore() {
  const module = await import(pathToFileURL(path.join(BUILT_CORE, 'shaketune_wasm.js')));
  module.initSync({ module: fs.readFileSync(path.join(BUILT_CORE, 'shaketune_wasm_bg.wasm')) });
  const { CoreError } = await import('../compute/client.js');
  const guarded = (call) => async (...args) => {
    try {
      return call(...args);
    } catch (error) {
      throw new CoreError({ code: error.name, values: error.values ?? {} });
    }
  };
  return {
    analyze: guarded((recording, parameters) => JSON.parse(module.analyze(recording, JSON.stringify(parameters)))),
    energiesMap: guarded((motorEnergies, speeds, angles) => module.energies_map(motorEnergies, speeds, angles)),
    advisedFilter: guarded((result, current) => module.advised_filter(result, current)),
  };
}
