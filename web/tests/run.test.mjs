// A test from the events of the program. The fixtures are the events of real runs of the program against the fake
// host of its tests, without their frames.
import assert from 'node:assert/strict';
import test from 'node:test';
import { applyEvent, excitedNow, progress, startRun } from '../printer/run.js';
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

test('the spectrum of a test is kept as it comes: the first belt stays, and the scale only grows', () => {
  const frame = (measurement, value, psd) => ({ event: 'frame', frame: { measurement, subject: { type: 'belt', value }, seconds: 1, freqs: { start: 0, step: 1, len: 3 }, psd } });
  const { run } = play([frame('belt_A', 'a', [1, 5, 2]), frame('belt_A', 'a', [1, 4, 2]), frame('belt_B', 'b', [1, 2, 1])], 'belts');
  assert.deepEqual([run.live.now.measurement, run.live.before.measurement, run.live.highest], ['belt_B', 'belt_A', 5]);
  // The passes of the motors replace each other, on one scale
  const speed = { event: 'frame', frame: { measurement: 'vib_2', subject: { type: 'speed' }, seconds: 1, freqs: { start: 0, step: 1, len: 2 }, psd: [1, 2] } };
  const motors = play([{ event: 'frame', frame: { ...speed.frame, measurement: 'vib_1', psd: [9, 9] } }, speed], 'motors').run;
  assert.deepEqual([motors.live.before, motors.live.highest], [null, 9]);
  assert.equal(play([{ event: 'frame' }]).run.live, null);
});

test('the frequency of the moment comes from the values that the test uses', () => {
  const live = { now: { seconds: 10 } };
  assert.equal(excitedNow({ ...startRun('x', 'run-1', { kind: 'input_shaper', min_freq: 20, hz_per_sec: 2 }), live }), 40);
  assert.equal(excitedNow({ ...startRun('hold', 'run-1', { kind: 'static_frequency', frequency: 40 }), live }), null);
});
