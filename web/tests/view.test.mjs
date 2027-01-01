import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_VIEW, formatView, parseView } from '../app/view.js';

test('the address says everything that the page shows, and only what is not the default', () => {
  assert.equal(formatView(DEFAULT_VIEW), '#');
  const view = { ...DEFAULT_VIEW, stop: 'y', drawer: true, doc: 'two_peaks', scale: 'db', zoom: [20, 80.5], demo: 'voron', variant: 'axes', table: true };
  assert.equal(formatView(view), '#demo=voron&stop=y&variant=axes&scale=db&zoom=20-80.5&table&drawer&doc=two_peaks');
  assert.deepEqual(parseView(formatView(view)), view);
  assert.deepEqual(parseView(''), DEFAULT_VIEW);
});

test('an address that says something wrong gives the default for it', () => {
  const view = parseView('#stop=nowhere&scale=loud&zoom=80-20&drawer');
  assert.deepEqual(view, { ...DEFAULT_VIEW, drawer: true });
  assert.equal(parseView('#zoom=abc').zoom, null);
});
