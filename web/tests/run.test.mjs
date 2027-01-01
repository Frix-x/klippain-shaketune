// A test from the events of the program. The fixtures are the events of real runs of the program against the fake
// host of its tests, without their frames.
import assert from 'node:assert/strict';
import test from 'node:test';
import { applyEvent, progress, startRun } from '../printer/run.js';
import { fixture } from './helpers.mjs';

const END = { event: 'end', exit_code: 0 };

function play(events, slot = 'y') {
  let run = startRun(slot, 'run-1');
  let end = null;
  events.forEach((event, index) => ({ run, end } = applyEvent(run, event, 1000 + index)));
  return { run, end };
}

test('a test that ends well gives its result, with the printer restored', () => {
  const events = fixture('run_input_shaper_y');
  assert.equal(play(events).end, null, 'the program still runs until the component tells its end');
  const { run, end } = play([...events, END]);
  assert.equal(run.step, 'done');
  assert.deepEqual(end, { slot: 'y', failure: null, restored: true, resultPath: events.find((event) => event.event === 'result').path });
});

test('the time left comes from the duration that the program announced', () => {
  const events = fixture('run_belts');
  const hello = events.findIndex((event) => event.event === 'hello');
  const { run } = play(events.slice(0, hello + 4), 'belts');
  assert.deepEqual([run.measurement, run.subject], [{ index: 1, count: 2 }, { type: 'belt', value: 'a' }]);
  const seconds = events[hello].seconds;
  const halfway = progress(run, run.helloAt + (seconds / 2) * 1000);
  assert.ok(Math.abs(halfway.part - 0.5) < 1e-9 && Math.abs(halfway.left - seconds / 2) < 1e-9);
  assert.deepEqual(progress(run, run.helloAt + seconds * 3000), { part: 1, left: 0 });
  assert.equal(progress(startRun('x'), 0), null);
});

test('a stopped test says that the printer was restored before its error', () => {
  const events = [...fixture('run_stopped'), { event: 'error', code: 'stopped', values: {} }, { event: 'end', exit_code: 1 }];
  const { end } = play(events, 'x');
  assert.deepEqual(end, { slot: 'x', failure: { code: 'stopped', values: {} }, restored: true, resultPath: null });
});

test('an error after the preparation, without a restore, leaves the printer changed', () => {
  const events = [{ event: 'status', step: 'preparing' }, { event: 'error', code: 'restore_failed', values: {} }, END];
  assert.equal(play(events).end.restored, false);
  // A refusal changed nothing
  assert.equal(play([{ event: 'status', step: 'reading' }, { event: 'error', code: 'not_homed', values: {} }, END]).end.restored, true);
  // A program that was killed said nothing: the code of its end tells
  const killed = play([{ event: 'status', step: 'measuring' }, { event: 'end', exit_code: -9 }]).end;
  assert.deepEqual([killed.failure, killed.restored], [{ code: 'program_ended', values: { exit_code: -9 } }, true]);
});

test('unknown events and fields are ignored', () => {
  const { run, end } = play([{ event: 'from_the_future', step: 'done' }, { event: 'frame', frame: {} }]);
  assert.deepEqual([run.step, end], ['starting', null]);
});
