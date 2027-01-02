// A printer for the journeys: the files of the page at the addresses of the Moonraker component, and a Moonraker that
// answers on its websocket with the events of real tests. tools/serve_page.py serves the same addresses for people.
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPOSITORY = fileURLToPath(new URL('../../..', import.meta.url));
const PAGE = '/server/shaketune/';
const FOLDERS = [
  [`${PAGE}core/`, 'dist/wasm'],
  [`${PAGE}docs/`, 'docs'],
  [PAGE, 'web'],
];
const RESULTS = '/server/files/config/ShakeTune_results/';
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.woff2': 'font/woff2', '.md': 'text/markdown' };
const WEBSOCKET_KEY = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';
const EVENT_MS = 15;

function findFile(address) {
  const [start, folder] = FOLDERS.find(([prefix]) => address.startsWith(prefix)) ?? [];
  if (!start) return null;
  const root = path.join(REPOSITORY, folder);
  const file = path.join(root, address.slice(start.length) || 'index.html');
  return file.startsWith(root) && fs.existsSync(file) && fs.statSync(file).isFile() ? file : null;
}

/** One text frame of a websocket, as a server sends it */
function frame(text) {
  const content = Buffer.from(text);
  const length = content.length < 126 ? [content.length] : content.length < 65536 ? [126, content.length >> 8, content.length & 255] : [127, 0, 0, 0, 0, ...[24, 16, 8, 0].map((shift) => (content.length >>> shift) & 255)];
  return Buffer.concat([Buffer.from([0x81, ...length]), content]);
}

/** The text frames of a client among the bytes that it sent, and the bytes of a frame that is not complete yet */
function readFrames(bytes) {
  const texts = [];
  let at = 0;
  while (bytes.length - at >= 6) {
    const small = bytes[at + 1] & 127;
    const header = small < 126 ? 2 : small === 126 ? 4 : 10;
    if (bytes.length - at < header + 4) break;
    const length = small < 126 ? small : small === 126 ? bytes.readUInt16BE(at + 2) : Number(bytes.readBigUInt64BE(at + 2));
    if (bytes.length - at < header + 4 + length) break;
    const mask = bytes.subarray(at + header, at + header + 4);
    const content = Buffer.from(bytes.subarray(at + header + 4, at + header + 4 + length)).map((byte, index) => byte ^ mask[index % 4]);
    if ((bytes[at] & 15) === 1) texts.push(content.toString());
    at += header + 4 + length;
  }
  return { texts, rest: bytes.subarray(at) };
}

/**
 * @param {{proposals: object[], version?: string}} setup
 */
export async function startPrinter({ proposals, version = '8.0.0' }) {
  const sockets = new Set();
  let timer = null;
  let runs = 0;
  let watchedUntil = 0;
  const printer = {
    version,
    /** The version in the manifest of the files of the page */
    filesVersion: version,
    homed: 'xyz',
    print: 'standby',
    klippy: 'ready',
    needsRestore: false,
    /** Why the program gives no proposal, as `{code, values}` */
    proposeError: null,
    running: null,
    lastRun: null,
    /** Seconds since the `hello` of the program that runs, as the component counts them */
    elapsed: 2,
    online: true,
    /** Names and contents of the files of the results folder */
    files: new Map(),
    /** Methods that the page called, in their order */
    calls: [],
    /** The events of the next test, the number of events after which it waits, whether the program dies there, and the code of a refusal */
    next: { events: [], pauseAfter: Infinity, dies: false, refused: null },

    notify(method, ...params) {
      for (const socket of sockets) socket.write(frame(JSON.stringify({ jsonrpc: '2.0', method, params })));
    },
    setStatus(status) {
      Object.assign(printer, { homed: status.toolhead?.homed_axes ?? printer.homed, print: status.print_stats?.state ?? printer.print });
      printer.notify('notify_status_update', status, 0);
    },
    /** Moonraker goes away, and refuses the page until `online` is true again */
    disconnect() {
      printer.online = false;
      for (const socket of sockets) socket.destroy();
    },
    /** Relay the events that wait, up to the place where the program pauses. Its last event is the `end` of the component */
    play() {
      const relay = () => {
        timer = null;
        const state = printer.running;
        if (!state) return;
        const { events, pauseAfter, dies } = state.script;
        if (state.sent >= pauseAfter && !dies) return;
        const isDead = state.sent >= pauseAfter;
        // A program that is killed says nothing: the component tells its end, and a journal is left
        const event = isDead ? { event: 'error', code: 'program_ended', values: { exit_code: -9 } } : events[state.sent++];
        if (['hello', 'status', 'measurement', 'result', 'error'].includes(event.event)) state[event.event] = event;
        if (event.event !== 'frame' || Date.now() < watchedUntil) printer.notify('notify_shaketune', { run: state.run, event });
        if (!isDead && state.sent < events.length) return void (timer = setTimeout(relay, EVENT_MS));
        if (isDead) printer.needsRestore = true;
        if (state.command === 'restore' && !state.error) printer.needsRestore = false;
        printer.running = null;
        printer.lastRun = describe(state);
        printer.notify('notify_shaketune', { run: state.run, event: { event: 'end', exit_code: isDead ? -9 : state.error ? 1 : 0 } });
      };
      relay();
    },
    resume() {
      if (printer.running) printer.running.script.pauseAfter = Infinity;
      printer.play();
    },
  };

  /** What the component tells of a program to a page that arrives later */
  const describe = ({ run, command, test, hello, status, measurement, result, error }) => ({ run, command, test, hello, status, measurement, result, error });

  /** Start a program, or refuse as the component does: an error 409 whose message is a code */
  function startProgram(command, test, script) {
    if (printer.next.refused) throw new Error(printer.next.refused);
    if (printer.running) throw new Error('busy');
    runs += 1;
    printer.running = { run: `run-${runs}`, command, test, hello: null, status: null, measurement: null, result: null, error: null, sent: 0, script };
    timer = setTimeout(printer.play, EVENT_MS);
    return { run: printer.running.run };
  }

  const methods = {
    'server.info': () => ({ klippy_state: printer.klippy, moonraker_version: 'v0.9.3' }),
    'printer.info': () => ({ hostname: 'testprinter', state: printer.klippy }),
    'printer.objects.subscribe': () => ({ status: { toolhead: { homed_axes: printer.homed }, print_stats: { state: printer.print }, webhooks: { state: printer.klippy } } }),
    'printer.emergency_stop': () => 'ok',
    // Frames are relayed for 30 s after a page asked for them
    'server.shaketune.watch': () => {
      watchedUntil = Date.now() + 30000;
      return { seconds: 30 };
    },
    'server.files.list': () => [...printer.files.keys()].map((name) => ({ path: `ShakeTune_results/${name}` })),
    'server.shaketune.propose': () => ({
      version: printer.version,
      proposals,
      error: printer.proposeError,
      running: printer.running && { ...describe(printer.running), elapsed: printer.running.hello ? printer.elapsed : null },
      last_run: printer.lastRun,
      needs_restore: printer.needsRestore && !printer.running,
      files: { recordings: 'shaketune_recordings', results: 'config/ShakeTune_results' },
    }),
    'server.shaketune.start': ({ test }) => startProgram('run', test, { ...printer.next }),
    'server.shaketune.stop': () => {
      // The program restores the printer, then ends with the error "stopped"
      const state = printer.running;
      if (!state) return { run: null };
      clearTimeout(timer);
      const stopped = [{ event: 'status', step: 'restoring' }, { event: 'status', step: 'restored' }, { event: 'error', code: 'stopped', values: {} }];
      state.script = { events: [...state.script.events.slice(0, state.sent), ...stopped], pauseAfter: Infinity, dies: false };
      timer = setTimeout(printer.play, EVENT_MS);
      return { run: state.run };
    },
    'server.shaketune.restore': () => startProgram('restore', null, { events: [{ event: 'status', step: 'restored' }], pauseAfter: printer.next.restorePauses ? 0 : Infinity, dies: false }),
  };

  const server = http.createServer((request, response) => {
    const address = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
    const send = (status, content, type) => {
      response.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-cache' });
      response.end(content);
    };
    if (address.startsWith(RESULTS)) {
      const content = printer.files.get(address.slice(RESULTS.length));
      return content === undefined ? send(404, 'not found', 'text/plain') : send(200, content, 'application/json');
    }
    if (address === `${PAGE}manifest.json`) return send(200, JSON.stringify({ version: printer.filesVersion }), 'application/json');
    const file = findFile(address);
    if (!file) return send(404, 'not found', 'text/plain');
    send(200, fs.readFileSync(file), TYPES[path.extname(file)] ?? 'application/octet-stream');
  });

  server.on('upgrade', (request, socket) => {
    if (request.url !== '/websocket' || !printer.online) return socket.destroy();
    const accept = crypto.createHash('sha1').update(request.headers['sec-websocket-key'] + WEBSOCKET_KEY).digest('base64');
    socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`);
    sockets.add(socket);
    let received = Buffer.alloc(0);
    socket.on('data', (bytes) => {
      const { texts, rest } = readFrames(Buffer.concat([received, bytes]));
      received = rest;
      for (const text of texts) {
        const { id, method, params } = JSON.parse(text);
        printer.calls.push(method);
        let answer;
        try {
          answer = { result: methods[method](params ?? {}) };
        } catch (error) {
          answer = { error: { code: 409, message: error.message } };
        }
        socket.write(frame(JSON.stringify({ jsonrpc: '2.0', id, ...answer })));
      }
    });
    socket.on('close', () => sockets.delete(socket));
    socket.on('error', () => sockets.delete(socket));
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return {
    printer,
    address: `http://127.0.0.1:${server.address().port}${PAGE}`,
    close() {
      clearTimeout(timer);
      for (const socket of sockets) socket.destroy();
      return new Promise((resolve) => server.close(resolve));
    },
  };
}
