// The printer through Moonraker, against a socket that answers as Moonraker and the component do. The events are the
// ones of real tests, with the `end` that the component adds.
import assert from 'node:assert/strict';
import test from 'node:test';
import { blockedBy, createMoonraker, runOf } from '../printer/moonraker.js';
import { fixture, readJson } from './helpers.mjs';

const proposals = readJson('printer/demo/proposals.json');
const RESULTS = '../files/config/ShakeTune_results/';
const END = { event: 'end', exit_code: 0 };
const settled = () => new Promise((resolve) => setTimeout(resolve, 20));
const program = (more) => ({ run: 'run-1', command: 'run', test: null, hello: null, status: null, measurement: null, result: null, error: null, ...more });

/** A Moonraker in memory: what the page calls, and what it reads */
function createPrinter() {
  const printer = {
    version: '8.0.0',
    filesVersion: '8.0.0',
    running: null,
    lastRun: null,
    needsRestore: false,
    error: null,
    status: { toolhead: { homed_axes: 'xyz' }, print_stats: { state: 'standby' }, webhooks: { state: 'ready' } },
    files: {},
    calls: [],
    read: [],
    refusal: null,
    sockets: [],
    notify(method, ...params) {
      printer.sockets.at(-1).dispatchEvent(new MessageEvent('message', { data: JSON.stringify({ method, params }) }));
    },
    relay: (event, run = 'run-1') => printer.notify('notify_shaketune', { run, event }),
  };
  const start = () => {
    if (printer.refusal) throw new Error(printer.refusal);
    return { run: 'run-1' };
  };
  const answers = {
    'server.info': () => ({ klippy_state: printer.status.webhooks.state }),
    'printer.info': () => ({ hostname: 'voron' }),
    'printer.objects.subscribe': () => ({ status: printer.status }),
    'server.shaketune.propose': () => ({
      version: printer.version,
      proposals,
      error: printer.error,
      running: printer.running,
      last_run: printer.lastRun,
      needs_restore: printer.needsRestore,
      files: { results: 'config/ShakeTune_results', recordings: 'shaketune_recordings' },
    }),
    'server.shaketune.start': start,
    'server.shaketune.restore': start,
    'server.shaketune.stop': () => ({ run: 'run-1' }),
    'printer.emergency_stop': () => 'ok',
    'server.files.list': () => Object.keys(printer.files).map((name) => ({ path: `ShakeTune_results/${name}` })),
  };
  const network = {
    openSocket() {
      const socket = new EventTarget();
      socket.readyState = WebSocket.OPEN;
      socket.send = (text) => {
        const { id, method, params } = JSON.parse(text);
        printer.calls.push([method, params]);
        let answer;
        try {
          answer = { result: answers[method](params) };
        } catch (error) {
          answer = { error: { code: 409, message: error.message } };
        }
        queueMicrotask(() => socket.dispatchEvent(new MessageEvent('message', { data: JSON.stringify({ id, ...answer }) })));
      };
      socket.close = () => socket.dispatchEvent(new Event('close'));
      printer.sockets.push(socket);
      queueMicrotask(() => socket.dispatchEvent(new Event('open')));
      return socket;
    },
    async fetch(address) {
      if (address === 'manifest.json') return Response.json({ version: printer.filesVersion });
      printer.read.push(address.slice(RESULTS.length));
      const content = printer.files[address.slice(RESULTS.length)];
      return content === undefined ? new Response('', { status: 404 }) : new Response(content);
    },
  };
  return { printer, network };
}

async function connect(change = () => {}) {
  const { printer, network } = createPrinter();
  change(printer);
  const source = createMoonraker(network);
  await settled();
  return { printer, source, state: () => source.state() };
}

test('a printer that is ready proposes every test, with one start for each', async () => {
  const { state, source } = await connect();
  assert.deepEqual([state().link, state().name, state().blocked, state().versions], ['ready', 'voron', null, null]);
  assert.deepEqual(Object.keys(state().proposals), ['sensor', 'belts', 'x', 'y', 'hold', 'motors']);
  assert.equal(state().proposals.y.test.axis, 'y');
  source.close();
});

test('the history says which result is the last one of each measurement, and only these are read', async () => {
  const line = (name, kind, axis) => JSON.stringify({ date: `20270101_${name}`, test: kind, axis, result: `/home/pi/printer_data/config/ShakeTune_results/${name}.json` });
  const { printer, state, source } = await connect((printer) => {
    printer.files = {
      'history.jsonl': [line('1', 'input_shaper', 'y'), '{"cut', line('2', 'input_shaper', 'x'), line('3', 'input_shaper', 'y'), line('4', 'belts', null), '{"date":"5","test":"input_shaper","result":"5.json"}'].join('\n'),
      '2.json': JSON.stringify(readJson('printer/demo/x.json')),
      '3.json': JSON.stringify(readJson('printer/demo/y.json')),
      '4.json': 'not a result',
    };
  });
  assert.deepEqual(printer.read.sort(), ['2.json', '3.json', '4.json', 'history.jsonl']);
  const fresh = await connect();
  assert.deepEqual(fresh.printer.read, [], 'a printer without a history is not asked for one');
  fresh.source.close();
  assert.deepEqual(Object.keys(state().results).sort(), ['x', 'y']);
  assert.equal(state().results.y.date, '20270101_3');
  source.close();
});

test('a test shows its result as soon as it is written, and frees the page at the end of the program', async () => {
  const events = fixture('run_input_shaper_y');
  const { printer, state, source } = await connect();
  const name = 'input_shaper_y_20270101_221020.json';
  printer.files[name] = JSON.stringify(readJson('printer/demo/y.json'));
  source.start('y');
  assert.equal(state().run.step, 'starting');
  await settled();
  assert.deepEqual(printer.calls.at(-1), ['server.shaketune.start', { test: proposals[3].test }]);
  for (const event of events.slice(0, 6)) printer.relay(event);
  assert.deepEqual([state().run.id, state().run.step, state().run.subject, state().run.measurement.count], ['run-1', 'measuring', { type: 'axis', value: 'y' }, 1]);
  for (const event of events.slice(6)) printer.relay(event.event === 'result' ? { ...event, path: `/home/pi/results/${name}` } : event);
  await settled();
  assert.deepEqual([state().run.step, state().results.y.result.data.subject.value, state().results.y.date], ['done', 'y', '20270101_221020']);
  printer.relay(END);
  await settled();
  assert.deepEqual([state().run, state().lastEnd.failure, state().lastEnd.restored], [null, null, true]);
  source.close();
});

test('a refusal of the component has its code, and a page that was slower follows the test of the other one', async () => {
  const refused = await connect((printer) => (printer.refusal = 'program_changed'));
  refused.source.start('x');
  await settled();
  assert.deepEqual([refused.state().run, refused.state().lastEnd.failure.code], [null, 'program_changed']);
  refused.source.close();

  const events = fixture('run_belts');
  const slower = await connect((printer) => (printer.refusal = 'busy'));
  slower.printer.running = program({ run: 'run-9', test: proposals[1].test, hello: events[2], status: events[4], measurement: events[5], elapsed: 12 });
  slower.source.start('x');
  await settled();
  assert.deepEqual([slower.state().run.id, slower.state().run.slot, slower.state().lastEnd], ['run-9', 'belts', null]);
  slower.source.close();
});

test('a stop ends with the printer restored', async () => {
  const { printer, state, source } = await connect();
  source.start('x');
  await settled();
  for (const event of fixture('run_stopped').slice(0, 6)) printer.relay(event);
  source.stop();
  assert.equal(state().run.stopping, true);
  for (const event of [...fixture('run_stopped').slice(6), { event: 'error', code: 'stopped', values: {} }]) printer.relay(event);
  assert.equal(state().run.failure.code, 'stopped', 'the program still runs until its end is told');
  printer.relay({ event: 'end', exit_code: 1 });
  await settled();
  assert.deepEqual([state().run, state().lastEnd.failure.code, state().lastEnd.restored], [null, 'stopped', true]);
  source.close();
});

test('a program that dies is told, and the restore of the printer is a program that is followed', async () => {
  const { printer, state, source } = await connect();
  source.start('x');
  await settled();
  for (const event of fixture('run_stopped').slice(0, 6)) printer.relay(event);
  printer.needsRestore = true;
  printer.relay({ event: 'error', code: 'program_ended', values: { exit_code: -9 } });
  printer.relay({ event: 'end', exit_code: -9 });
  await settled();
  assert.deepEqual([state().run, state().lastEnd.failure.code, state().lastEnd.restored, state().needsRestore], [null, 'program_ended', false, true]);

  source.restore();
  await settled();
  assert.deepEqual([state().run.slot, state().run.id, printer.calls.at(-1)[0]], [null, 'run-1', 'server.shaketune.restore']);
  printer.needsRestore = false;
  printer.relay({ event: 'status', step: 'restored' });
  printer.relay(END);
  await settled();
  assert.deepEqual([state().run, state().needsRestore, state().lastEnd], [null, false, null]);
  source.close();
});

test('a page that arrives during a test shows it, with its time left', async () => {
  const events = fixture('run_belts');
  const running = program({ run: 'run-7', test: proposals[1].test, hello: events[2], status: events[4], measurement: events[6], elapsed: 10 });
  const { printer, state, source } = await connect((printer) => (printer.running = running));
  assert.deepEqual([state().run.id, state().run.slot, state().run.step, state().run.measurement.index], ['run-7', 'belts', 'measuring', 2]);
  assert.ok(Math.abs(performance.now() - state().run.helloAt - 10000) < 500);
  printer.relay({ event: 'status', step: 'restoring' }, 'run-7');
  assert.equal(state().run.step, 'restoring');
  source.close();
  const late = runOf({ ...running, elapsed: null }, 50000);
  assert.deepEqual([late.helloAt, late.changed, late.restored], [null, true, false]);
});

test('a page that arrives after a failure, or that missed the end of its test, is told how it went', async () => {
  const failed = program({ run: 'run-3', test: proposals[2].test, status: { event: 'status', step: 'restored' }, error: { event: 'error', code: 'late_answer', values: {} } });
  const after = await connect((printer) => (printer.lastRun = failed));
  assert.deepEqual([after.state().run, after.state().lastEnd.slot, after.state().lastEnd.failure.code, after.state().lastEnd.restored], [null, 'x', 'late_answer', true]);
  after.source.close();

  const missed = await connect();
  missed.source.start('x');
  await settled();
  missed.printer.lastRun = { ...failed, run: 'run-1' };
  missed.printer.notify('notify_klippy_ready');
  await settled();
  assert.deepEqual([missed.state().run, missed.state().lastEnd.failure.code], [null, 'late_answer']);
  missed.source.close();
});

test('what keeps a test from starting is told with the code of the program', async () => {
  assert.deepEqual(blockedBy({ klippy: 'ready', homed: 'xy', print: 'standby' }), { code: 'not_homed', values: {} });
  assert.equal(blockedBy({ klippy: 'ready', homed: 'xyz', print: 'paused' }).code, 'printing');
  assert.equal(blockedBy({ klippy: 'shutdown', homed: 'xyz', print: 'standby' }).code, 'host_not_ready');
  const { printer, state, source } = await connect();
  printer.notify('notify_status_update', { toolhead: { homed_axes: '' } }, 12.5);
  assert.equal(state().blocked.code, 'not_homed');
  printer.notify('notify_status_update', { toolhead: { homed_axes: 'xyz' } }, 13);
  assert.equal(state().blocked, null);
  source.close();
  const unbuilt = await connect((printer) => (printer.error = { code: 'not_built', values: {} }));
  assert.equal(unbuilt.state().blocked.code, 'not_built');
  unbuilt.source.close();
});

test('versions that differ say what to do', async () => {
  const stale = await connect((printer) => (printer.version = '8.0.1'));
  assert.equal(stale.state().versions, 'restart_moonraker');
  stale.source.close();
  // The files changed after the page was loaded, then Moonraker was restarted with them
  const open = await connect();
  Object.assign(open.printer, { version: '8.0.1', filesVersion: '8.0.1' });
  open.printer.notify('notify_klippy_ready');
  await settled();
  assert.equal(open.state().versions, 'reload_page');
  open.source.close();
});

test('a lost Moonraker is told, and the page connects again by itself', async (context) => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  const { printer, network } = createPrinter();
  const source = createMoonraker(network);
  printer.sockets[0].close();
  assert.equal(source.state().link, 'lost');
  context.mock.timers.tick(2000);
  assert.equal(printer.sockets.length, 2);
  source.close();
});

test('a Moonraker without the component, or that does not trust the device, says so', async () => {
  const codeWith = async (message, refused) => {
    const { network } = createPrinter();
    const openSocket = network.openSocket;
    network.openSocket = () => {
      const socket = openSocket();
      const send = socket.send;
      socket.send = (text) => (refused(JSON.parse(text).method) ? socket.dispatchEvent(new MessageEvent('message', { data: JSON.stringify({ id: JSON.parse(text).id, error: { code: -32602, message } }) })) : send(text));
      return socket;
    };
    const source = createMoonraker(network);
    await settled();
    source.close();
    return source.state().failure.code;
  };
  assert.equal(await codeWith('Method not found', (method) => method.startsWith('server.shaketune')), 'component_missing');
  // What the real Moonraker answers to every call of a device that is not in its trusted clients
  assert.equal(await codeWith('Unauthorized', () => true), 'not_trusted');
});
