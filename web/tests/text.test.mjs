import assert from 'node:assert/strict';
import test from 'node:test';
import { clock, dateTime, duration, fill, setSentences, t } from '../text.js';

test('a sentence takes its values, and the plural of its count', () => {
  setSentences({ 'a.b': 'Start, {time}', 'unit.seconds': '{value} s', 'unit.minutes': '{value} min', things: { one: '{count} thing', other: '{count} things' } });
  assert.equal(t('a.b', { time: '2 min' }), 'Start, 2 min');
  assert.deepEqual([t('things', { count: 1 }), t('things', { count: 3 })], ['1 thing', '3 things']);
  assert.equal(t('not.there'), 'not.there');
  assert.deepEqual([duration(18.7), duration(137), duration(885)], ['20 s', '2 min', '15 min']);
});

test('the sentence of a finding is filled as its page writes it', () => {
  const summary = 'The peak at {freq:.0} Hz also moves ({part:.0%} of its energy is on the {subject} axis), {missing}.';
  const filled = fill(summary, { freq: 58.44, part: 0.4066, subject: 'x' });
  assert.equal(filled, 'The peak at 58 Hz also moves (41% of its energy is on the x axis), {missing}.');
  assert.equal(fill('{symmetry:.1}%', { symmetry: 98.88 }), '98.9%');
});

test('times are written for a person', () => {
  assert.deepEqual([clock(65.2), clock(-3), clock(600)], ['1:05', '0:00', '10:00']);
  // The dates of the program are in UTC: the page shows the time of the place of the user
  const zone = process.env.TZ;
  process.env.TZ = 'Europe/Paris';
  assert.match(dateTime('20270101_205809'), /Jan 1, 2027.*9:58\sPM/);
  process.env.TZ = 'Pacific/Auckland';
  assert.match(dateTime('20270101_205809'), /Jan 2, 2027.*9:58\sAM/);
  process.env.TZ = zone;
  assert.equal(dateTime('yesterday'), 'yesterday');
});
