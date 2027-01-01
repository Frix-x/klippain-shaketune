// A dropped file: a real recording analyzed by the core of the page, a result, and what cannot be read.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { createFileSource, kindOfRecording } from '../printer/file.js';
import { REPOSITORY, WEB, loadCore, needsBuiltCore } from './helpers.mjs';

const recording = fs.readFileSync(path.join(WEB, 'tests/fixtures/axes_map.stdata'));
const reference = (name) => fs.readFileSync(path.join(REPOSITORY, 'core/crates/core/tests/references', name));
const file = (name, bytes) => ({ name, arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length) });

async function open(name, bytes) {
  const source = createFileSource(file(name, bytes), await loadCore());
  for (let tries = 0; source.state().link !== 'ready' && tries < 500; tries++) await new Promise((resolve) => setTimeout(resolve, 10));
  return source.state();
}

test('a recording says its test in its first line, and an older one in its name', () => {
  assert.equal(kindOfRecording('anything.stdata', recording), 'axes_map');
  const old = reference('v7.1.stdata');
  assert.equal(kindOfRecording('inputshaper_20261228_120000_axis_X.stdata', old), 'input_shaper');
  assert.equal(kindOfRecording('vibrations_profile_20270101.stdata', old), 'vibrations_profile');
  assert.equal(kindOfRecording('recording.stdata', old), null);
});

test('a real recording is analyzed and shown in its place', { skip: needsBuiltCore }, async () => {
  const state = await open('axes_map_20270101_211937.stdata', recording);
  assert.deepEqual([state.source, state.canStart, state.failure], ['file', false, null]);
  assert.equal(state.results.sensor.result.data.axes_map, '-z, y, x');
});

test('a result file is shown as it is', { skip: needsBuiltCore }, async () => {
  const state = await open('input_shaper_20270101_205809.json', fs.readFileSync(path.join(WEB, 'printer/demo/y.json')));
  assert.equal(state.results.y.result.data.main_resonance.toFixed(1), '35.4');
});

test('what cannot be read says why, with a code that has its sentence', { skip: needsBuiltCore }, async () => {
  const codes = [];
  for (const [name, bytes] of [
    ['inputshaper_X.stdata', reference('v7.1.stdata')],
    ['belts_1.stdata', Buffer.from('not a recording')],
    ['notes.json', Buffer.from('{"a": 1}')],
    ['recording.stdata', reference('v6.stdata')],
  ]) {
    codes.push((await open(name, bytes)).failure.code);
  }
  assert.deepEqual(codes, ['too_short', 'invalid_file', 'not_a_result', 'unknown_test']);
});
