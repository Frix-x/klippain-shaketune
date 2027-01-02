import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_VIEW, formatView, parseView } from '../app/view.js';

test('the address says everything that the page shows, and only what is not the default', () => {
  assert.equal(formatView(DEFAULT_VIEW), '#');
  const view = { ...DEFAULT_VIEW, part: false, stop: 'y', goal: 'ringing', drawer: true, doc: 'two_peaks', scale: 'db', zoom: [20, 80.5], demo: 'voron', variant: 'axes', table: true };
  assert.equal(formatView(view), '#demo=voron&stop=y&variant=axes&scale=db&zoom=20-80.5&table&drawer&doc=two_peaks');
  assert.deepEqual(parseView(formatView(view)), view);
  assert.deepEqual(parseView(''), DEFAULT_VIEW);
  // The goal of the stop is open when the address names none
  assert.deepEqual([parseView('#stop=sensor').goal, parseView('#stop=motors').goal, parseView('#stop=hold').goal], ['sensor', 'lines', null]);
  assert.equal(formatView({ ...DEFAULT_VIEW, part: false, goal: null }), '#stop=sensor&goal=none');
  assert.equal(parseView('#stop=x&goal=none').goal, null);
  // The page opens on the simulated part, with every goal closed: an address without a stop
  assert.deepEqual([DEFAULT_VIEW.part, DEFAULT_VIEW.goal, parseView('#demo=voron').part, parseView('#stop=x').part], [true, null, true, false]);
  assert.equal(formatView({ ...DEFAULT_VIEW, goal: 'unicorns' }), '#goal=unicorns');
});

test('an address that says something wrong gives the default for it', () => {
  const view = parseView('#stop=nowhere&scale=loud&zoom=80-20&drawer');
  assert.deepEqual(view, { ...DEFAULT_VIEW, part: false, goal: 'sensor', drawer: true });
  assert.equal(parseView('#zoom=abc').zoom, null);
});
