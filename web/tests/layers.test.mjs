// A lower folder never imports a higher one, in the code and in the types written in comments.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { WEB, sourceFiles } from './helpers.mjs';

// From the lowest to the highest. A file only imports from its own layer and from the ones before it
const LAYERS = ['vendor', 'text.js', 'compute', 'printer', 'review', 'app', 'graphs', 'measurements', 'screens', 'main.js'];
const layerOf = (file) => LAYERS.indexOf(file.split(path.sep)[0]);

test('every file is in a known layer, and imports nothing above it', () => {
  const faults = [];
  for (const file of sourceFiles()) {
    assert.notEqual(layerOf(file), -1, `${file} is in no layer`);
    const content = fs.readFileSync(path.join(WEB, file), 'utf8');
    const imports = [...content.matchAll(/(?:from\s+|import\s*\(\s*)'(\.[^']+)'/g)].map((found) => found[1]);
    for (const imported of imports) {
      const target = path.normalize(path.join(path.dirname(file), imported));
      if (layerOf(target) > layerOf(file)) faults.push(`${file} imports ${target}`);
    }
  }
  assert.deepEqual(faults, []);
});

test('only printer/moonraker.js knows Moonraker and the component', () => {
  const others = sourceFiles().filter((file) => file !== path.join('printer', 'moonraker.js'));
  const knowing = others.filter((file) => /server\.shaketune|notify_|jsonrpc|\/websocket/.test(fs.readFileSync(path.join(WEB, file), 'utf8')));
  assert.deepEqual(knowing, []);
});
