// Every sentence is a key of locales/en.json, every key is used, and every code that a user can meet has its
// sentence: what happened, and what to do.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { REPOSITORY, WEB, readJson, sourceFiles, useSentences } from './helpers.mjs';
import { failureText } from '../app/failures.js';

const catalog = readJson('locales/en.json');
const keys = Object.keys(catalog);
const families = new Set(keys.map((key) => key.split('.')[0]));
const code = sourceFiles().map((file) => fs.readFileSync(path.join(WEB, file), 'utf8')).join('\n');
// A key written whole, and a key with a part that is computed: `error.${code}.what`
const literals = new Set([...code.matchAll(/'([a-z_]+(?:\.[a-z_0-9]+)+)'/g)].map((found) => found[1]));
const patterns = [...code.matchAll(/`([a-z_.]*)\$\{[^}]+\}([a-z_.]*)`/g)]
  .filter((found) => families.has(found[1].split('.')[0]))
  .map((found) => ({ start: found[1], end: found[2] }));
const rust = (file) => fs.readFileSync(path.join(REPOSITORY, 'core/crates', file), 'utf8');

test('every key that the code names exists', () => {
  const missing = [...literals].filter((key) => families.has(key.split('.')[0]) && !(key in catalog));
  assert.deepEqual(missing, []);
});

test('every key is used', () => {
  const isUsed = (key) => literals.has(key) || patterns.some(({ start, end }) => key.startsWith(start) && key.endsWith(end));
  assert.deepEqual(keys.filter((key) => !isUsed(key)), []);
});

test('every refusal of the program and every error of the core has its two sentences', () => {
  const program = [...rust('runner/src/error.rs').matchAll(/=> "([a-z_0-9]+)",/g)].map((found) => found[1]);
  const core = [...rust('core/src/error.rs').matchAll(/=> "([a-z_0-9]+)",/g)].map((found) => found[1]);
  assert.ok(program.length > 40 && core.length > 15, 'the codes were not found in the sources');
  const missing = [...program, ...core].flatMap((id) => [`error.${id}.what`, `error.${id}.do`]).filter((key) => !(key in catalog));
  assert.deepEqual(missing, []);
});

test('every step of a test has its words', () => {
  const steps = /pub enum Step \{([\s\S]*?)\n\}/.exec(rust('runner/src/events.rs'))[1];
  const names = [...steps.matchAll(/^\s{4}([A-Z]\w+),/gm)].map((found) => found[1].replace(/(?<!^)([A-Z])/g, '_$1').toLowerCase());
  assert.equal(names.length, 9);
  assert.deepEqual(names.filter((name) => !(`step.${name}` in catalog)), []);
});

test('every level of the belts has its word', () => {
  const levels = /pub enum ScoreLevel \{([\s\S]*?)\n\}/.exec(rust('core/src/analyses/belts.rs'))[1];
  const names = [...levels.matchAll(/^\s{4}([A-Z]\w+),/gm)].map((found) => found[1].replace(/(?<!^)([A-Z])/g, '_$1').toLowerCase());
  assert.equal(names.length, 6);
  assert.deepEqual(names.filter((name) => !(`belts_level.${name}` in catalog)), []);
  // A level that is not a good one is something to look at, with its own sentence
  assert.deepEqual(names.slice(2).filter((name) => !(`level.belts_${name}` in catalog)), []);
});

test('a sentence is short, and ends as a sentence', () => {
  const texts = keys.filter((key) => key.startsWith('error.')).map((key) => [key, catalog[key]]);
  assert.deepEqual(texts.filter(([, text]) => text.length > 110 || !/[.)]$/.test(text)).map(([key]) => key), []);
});

test('a failure gives what happened and what to do, also when its code is not known', () => {
  useSentences();
  assert.equal(failureText({ code: 'late_answer', values: {} }).what, 'Another command kept the printer busy.');
  assert.match(failureText({ code: 'from_the_future', values: {} }).what, /from_the_future/);
  const inner = { code: 'analysis_failed', values: { code: 'too_short', values: { samples: 2, needed: 4097 } } };
  assert.equal(failureText(inner).what, 'The recording is too short.');
});
