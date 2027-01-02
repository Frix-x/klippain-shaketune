// The signs and the list of what to look at, on the results of a real printer.
import assert from 'node:assert/strict';
import test from 'node:test';
import { SLOTS } from '../printer/source.js';
import { GOAL_ORDER, goalOf, goalSign, stopOf } from '../review/goals.js';
import { itemsOf, review, signOf } from '../review/signs.js';
import { demoResult } from './helpers.mjs';

const results = Object.fromEntries(SLOTS.map((slot) => [slot, { result: demoResult(slot), date: null }]));

test('a measurement has the sign of its worst finding', () => {
  const signs = Object.fromEntries(SLOTS.map((slot) => [slot, signOf(slot, results)]));
  assert.deepEqual(signs, { sensor: 'look', belts: 'good', x: 'good', y: 'look', motors: 'good', hold: 'good' });
  assert.equal(signOf('x', {}), 'none');
  assert.deepEqual(itemsOf('y', results.y).map((item) => [item.id, item.sign]), [['two_peaks', 'look'], ['rocking_carriage', 'later']]);
});

test('what to look at comes in the order of the work', () => {
  const { measured, look, later } = review(SLOTS, results);
  assert.equal(measured, 6);
  assert.deepEqual(look.map((item) => `${item.slot} ${item.id}`), ['sensor axes_map_differs', 'y two_peaks']);
  assert.deepEqual(later.map((item) => `${item.slot} ${item.id}`), ['y rocking_carriage']);
  assert.deepEqual(review(SLOTS, {}), { measured: 0, look: [], later: [] });
});

test('the level of the belts is a sign, as the core gave it', () => {
  const withLevel = (level) => {
    const result = structuredClone(results.belts.result);
    result.data.comparison.score_level = level;
    return signOf('belts', { belts: { result, date: null } });
  };
  const levels = ['excellent', 'good', 'acceptable', 'possible_problem', 'likely_problem', 'problem_detected'];
  assert.deepEqual(levels.map(withLevel), ['good', 'good', 'later', 'look', 'look', 'look']);
});

test('a result of an older core, without findings, is read', () => {
  const result = structuredClone(results.y.result);
  delete result.findings;
  assert.equal(signOf('y', { y: { result, date: null } }), 'good');
});

test('axes that are mixed up are one cause, told once by the Sensor test when it knows', () => {
  const clear = structuredClone(results.sensor.result);
  clear.findings = [];
  const dated = (result, date) => ({ result, date });
  const lookOf = (given) => review(SLOTS, given).look.map((item) => `${item.slot} ${item.id}`);
  // Alone, the test of the axis says it
  assert.deepEqual(lookOf({ x: results.x }), ['x wrong_axes_map']);
  // The Sensor test says the same thing better, whenever it was made
  assert.deepEqual(lookOf({ x: results.x, sensor: results.sensor }), ['sensor axes_map_differs']);
  // A Sensor test that found nothing after the test of the axis: the flag of the axis is an old one
  assert.deepEqual(lookOf({ x: dated(results.x.result, '20270101_100000'), sensor: dated(clear, '20270101_110000') }), []);
  // The other way round, the sensor may have been moved since: the axis still says it
  assert.deepEqual(lookOf({ x: dated(results.x.result, '20270101_120000'), sensor: dated(clear, '20270101_110000') }), ['x wrong_axes_map']);
});

test('a goal never has a better sign than one of its measurements, and opens on what it needs first', () => {
  assert.deepEqual(GOAL_ORDER, ['sensor', 'belts', 'ringing', 'lines', 'unicorns']);
  const signs = Object.fromEntries(GOAL_ORDER.map((goal) => [goal, goalSign(goal, results)]));
  assert.deepEqual(signs, { sensor: 'look', belts: 'good', ringing: 'look', lines: 'good', unicorns: 'look' });
  assert.equal(goalSign('ringing', { x: results.belts }), 'none', 'a measurement that is missing is said');
  assert.deepEqual([goalOf('x'), goalOf('y'), goalOf('motors'), goalOf('hold'), goalOf('part')], ['ringing', 'ringing', 'lines', null, 'unicorns']);
  // The first measurement that is missing, else the first that asks to be looked at
  assert.deepEqual([stopOf('ringing', {}), stopOf('ringing', { x: results.x }), stopOf('ringing', results)], ['x', 'y', 'y']);
});
