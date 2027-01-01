// The pages of docs/ that the page shows: each finding of the core and each test has one, with what the page reads.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { docAddress, parseDoc } from '../app/docs.js';
import { fill } from '../text.js';
import { REPOSITORY, demoResult } from './helpers.mjs';

const read = (id) => parseDoc(fs.readFileSync(path.join(REPOSITORY, docAddress(id)), 'utf8'));

test('every test has its page, with a title and an explanation', () => {
  for (const kind of ['axes_map', 'belts', 'input_shaper', 'static_frequency', 'vibrations_profile']) {
    assert.equal(docAddress(kind), `docs/tests/${kind}.md`);
    const page = read(kind);
    assert.ok(page.title && page.body.includes('## '), kind);
  }
});

test('the sentence of a finding is filled with the values of a real result', () => {
  const findings = ['x', 'y'].flatMap((slot) => demoResult(slot).findings);
  assert.deepEqual(findings.map((finding) => finding.id), ['wrong_axes_map', 'two_peaks', 'rocking_carriage']);
  for (const finding of findings) {
    const sentence = fill(read(finding.id).summary, { ...finding.values, subject: finding.subject });
    assert.ok(sentence.length > 20 && !sentence.includes('{'), sentence);
  }
  assert.equal(fill(read('two_peaks').summary, findings[1].values), 'Something else moves at 58 Hz, besides the main peak at 36 Hz. A good axis has one peak.');
});

test('every detector of the core has a page that the page can read', () => {
  const detectors = fs.readFileSync(path.join(REPOSITORY, 'core/crates/core/src/findings/mod.rs'), 'utf8');
  const ids = [...detectors.matchAll(/^mod (\w+);/gm)].map((found) => found[1]).filter((id) => id !== 'sensor_axes');
  assert.ok(ids.length >= 5);
  for (const id of ids) assert.ok(read(id).title && read(id).summary, id);
});
