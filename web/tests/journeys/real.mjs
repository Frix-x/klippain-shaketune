// One journey against the real Moonraker, with the real component and the stand-in for the program of its tests.
//   SHAKETUNE_MOONRAKER_DIR=<checkout of Moonraker> node tests/journeys/real.mjs [python with its requirements]
// No host is connected to this Moonraker, so the page shows no Start: the tests are started as another page would,
// and the page must follow them. It needs the built core: python3 tools/dist.py --wasm.
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { fileURLToPath } from 'node:url';
import { openBrowser } from './browser.mjs';

const checkout = process.env.SHAKETUNE_MOONRAKER_DIR;
if (!checkout) throw new Error('SHAKETUNE_MOONRAKER_DIR is not set to a checkout of Moonraker');
const python = process.argv[2] ?? 'python3';
const STATE = 'shaketunePage.state()';
const BANNER = `(document.querySelector('#banner')?.innerText ?? '')`;
const shown = (selector) => `[...document.querySelectorAll(${JSON.stringify(selector)})].some((element) => element.offsetWidth)`;

const server = spawn('timeout', ['300', python, fileURLToPath(new URL('./real_printer.py', import.meta.url)), checkout], { stdio: ['pipe', 'pipe', 'inherit'] });
const [line] = await once(server.stdout, 'data');
const { port } = JSON.parse(String(line));
const browser = await openBrowser({ width: 1440, height: 900 });
const other = new WebSocket(`ws://127.0.0.1:${port}/websocket`);
await once(other, 'open');
let lastId = 0;
/** A call of another page of the same printer */
const call = (method, params) => other.send(JSON.stringify({ jsonrpc: '2.0', id: ++lastId, method, params }));
const told = [];
const check = async (what, expression, seconds = 30) => {
  await browser.until(expression, seconds).catch(async () => {
    throw new Error(`never: ${what}. The page says: ${await browser.evaluate(`${BANNER} + ' ' + JSON.stringify({ ...${STATE}.printer, results: null, proposals: null })`)}`);
  });
  told.push(what);
};

try {
  await browser.goto(`http://127.0.0.1:${port}/server/shaketune/#stop=x`);
  await check('the page is served and connects', `globalThis.shaketunePage?.state().printer.link === 'ready'`);
  await check('the versions are the same', `${STATE}.printer.versions === null && !${shown('#banner')}`);
  await check('a printer whose host is not ready has no green dot and no Start', `document.querySelector('.who').dataset.link === 'waiting' && !${shown('[data-do="start"]')} && /firmware of the printer is not ready/.test(document.querySelector('[data-refusal]').innerText)`);
  await check('the proposals of the program are read', `!!${STATE}.printer.proposals.x.test && ${STATE}.printer.proposals.belts.unavailable === 'kinematics_without_belts'`);

  const slow = { kind: 'input_shaper', axis: 'x', frames: 60, interval: 0.05 };
  call('server.shaketune.start', { test: slow });
  await check('a test started elsewhere is followed, with its progress', `${STATE}.printer.run?.step === 'measuring' && ${shown('.now progress')} && ${shown('[data-do="stop"]')}`);
  await check('its curve is drawn from the frames that the page asked for', `!!${STATE}.printer.run?.live && shaketunePage.figures().some((one) => one.plate === 'live')`);
  await check('its result is read from the files of the printer', `!!${STATE}.printer.results.x`);
  await check('the end of the program frees the page, with no message', `${STATE}.printer.run === null && ${STATE}.printer.lastEnd?.failure === null && !${shown('#banner')}`);

  call('server.shaketune.start', { test: { ...slow, frames: 2000 } });
  await check('a second test runs', `${STATE}.printer.run?.step === 'measuring'`);
  await browser.press('[data-do="stop"]');
  await check('Stop restores the printer and says so calmly', `${STATE}.printer.run === null && ${STATE}.printer.lastEnd?.failure.code === 'stopped' && ${STATE}.printer.lastEnd.restored && !${STATE}.printer.needsRestore && /The test was stopped/.test(${BANNER})`);

  call('server.shaketune.start', { test: { kind: 'input_shaper', axis: 'y', dies: true } });
  await check('a program that dies leaves a printer to put back', `${STATE}.printer.run === null && ${STATE}.printer.needsRestore && ${shown('[data-do="restore"]')}`);
  await browser.press('[data-do="restore"]');
  await check('one button puts it back', `${STATE}.printer.run === null && !${STATE}.printer.needsRestore && !${shown('[data-do="restore"]')}`);
  for (const error of browser.errors) throw new Error(`the page said: ${error}`);
  console.log(told.map((what) => `ok  ${what}`).join('\n'));
} finally {
  other.close();
  await browser.close();
  server.stdin.end();
  await once(server, 'exit');
}
