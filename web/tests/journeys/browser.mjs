// Drives the page in a headless Chromium through its debugging port, with real presses. It needs no package: Node.js
// has the websocket and the browser is the one of the machine.
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const BROWSERS = ['chromium', 'chromium-browser', 'google-chrome', 'google-chrome-stable'];
// A browser that a stuck test leaves behind ends by itself
const LONGEST_LIFE_SECONDS = 300;
const KEYS = { Escape: 27, Tab: 9, Enter: 13, ArrowLeft: 37, ArrowRight: 39, ArrowUp: 38, ArrowDown: 40 };
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function findBrowser() {
  const names = process.env.CHROMIUM ? [process.env.CHROMIUM] : BROWSERS;
  const found = names.find((name) => spawnSync(name, ['--version'], { stdio: 'ignore' }).status === 0);
  if (!found) throw new Error(`No Chromium found (${names.join(', ')}). Set CHROMIUM to its program`);
  return found;
}

/**
 * @param {{width: number, height: number, touch?: boolean, calm?: boolean}} screen `calm` asks for reduced motion
 */
export async function openBrowser({ width, height, touch = false, calm = false }) {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'shaketune-browser-'));
  const options = ['--headless=new', '--hide-scrollbars', '--no-first-run', '--remote-debugging-port=0'];
  const browser = spawn(
    'timeout',
    [String(LONGEST_LIFE_SECONDS), findBrowser(), ...options, `--window-size=${width},${height}`, `--user-data-dir=${folder}`, 'about:blank'],
    { stdio: 'ignore' },
  );
  const close = async () => {
    const gone = new Promise((resolve) => browser.once('exit', resolve));
    browser.kill();
    await gone;
    fs.rmSync(folder, { recursive: true, force: true, maxRetries: 5 });
  };

  // The browser takes a free port and writes it in its folder
  let target = null;
  for (let tries = 0; tries < 200 && !target; tries++) {
    await sleep(100);
    try {
      const [port] = fs.readFileSync(path.join(folder, 'DevToolsActivePort'), 'utf8').split('\n');
      const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
      target = targets.find((candidate) => candidate.type === 'page');
    } catch {
      // Not started yet
    }
  }
  if (!target) {
    await close();
    throw new Error('The browser did not start');
  }

  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve) => socket.addEventListener('open', resolve));
  let lastId = 0;
  const waiting = new Map();
  const errors = [];
  socket.addEventListener('message', (message) => {
    const { id, result, error, method, params } = JSON.parse(message.data);
    if (id) return waiting.get(id)?.(result ?? error);
    if (method === 'Runtime.exceptionThrown') {
      errors.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
    }
    if (method === 'Runtime.consoleAPICalled' && params.type === 'error') {
      errors.push(params.args.map((argument) => argument.value ?? argument.description).join(' '));
    }
    if (method === 'Log.entryAdded' && params.entry.level === 'error') errors.push(`${params.entry.text} ${params.entry.url ?? ''}`);
  });
  const send = (method, params = {}) =>
    new Promise((resolve) => {
      waiting.set(++lastId, resolve);
      socket.send(JSON.stringify({ id: lastId, method, params }));
    });
  for (const domain of ['Runtime', 'Page', 'Log']) await send(`${domain}.enable`);
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: touch });
  if (touch) await send('Emulation.setTouchEmulationEnabled', { enabled: true });
  if (calm) await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });

  /** The value of an expression in the page. A promise is waited for */
  async function evaluate(expression) {
    const answer = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (answer.exceptionDetails) {
      throw new Error(`${expression.slice(0, 100)}: ${answer.exceptionDetails.exception?.description ?? answer.exceptionDetails.text}`);
    }
    return answer.result?.value;
  }

  /** Waits for something that the page says, and fails when it never comes */
  async function until(expression, seconds = 30) {
    for (const start = Date.now(); Date.now() - start < seconds * 1000; await sleep(50)) {
      if (await evaluate(expression)) return;
    }
    throw new Error(`never true: ${expression.slice(0, 120)}`);
  }

  /** Waits until nothing moves: no animation runs, and the controls keep their place during three frames */
  const settle = () =>
    evaluate(`(async () => {
      const frame = () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const places = () => document.getAnimations().some((animation) => animation.playState === 'running' && animation.effect.getComputedTiming().iterations !== Infinity)
        ? null
        : JSON.stringify([...document.querySelectorAll('button, canvas, #sheet path')].map((element) => element.getAttribute('d') ?? Object.values(element.getBoundingClientRect().toJSON()).map(Math.round)));
      const end = performance.now() + 8000;
      for (let last = null, same = 0; same < 3 && performance.now() < end; ) {
        await frame();
        const now = places();
        same = now && now === last ? same + 1 : 0;
        last = now;
      }
    })()`);

  /** The middle of the first visible element of a selector, and whether a press there reaches it */
  const place = (selector) =>
    evaluate(`(() => {
      const element = [...document.querySelectorAll(${JSON.stringify(selector)})].find((candidate) => candidate.offsetWidth);
      if (!element) return null;
      element.scrollIntoView({ block: 'nearest' });
      const box = element.getBoundingClientRect();
      const [x, y] = [box.left + box.width / 2, box.top + box.height / 2];
      const hit = document.elementFromPoint(x, y);
      return { x, y, reached: !!hit && (element.contains(hit) || hit.contains(element)) };
    })()`);

  /** A real press in the middle of an element, which must be visible and not covered */
  async function press(selector) {
    await settle();
    const target = await place(selector);
    if (!target) throw new Error(`missing: ${selector}`);
    if (!target.reached) errors.push(`covered: ${selector}`);
    if (touch) {
      await send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: target.x, y: target.y }] });
      await send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    } else {
      const button = { x: target.x, y: target.y, button: 'left', clickCount: 1 };
      await send('Input.dispatchMouseEvent', { type: 'mousePressed', ...button });
      await send('Input.dispatchMouseEvent', { type: 'mouseReleased', ...button });
    }
    await settle();
  }

  async function key(name, { shift = false } = {}) {
    const event = { key: name, code: name, windowsVirtualKeyCode: KEYS[name] ?? name.toUpperCase().charCodeAt(0), modifiers: shift ? 8 : 0 };
    const typed = name === 'Enter' ? '\r' : name.length === 1 ? name : undefined;
    await send('Input.dispatchKeyEvent', { type: 'keyDown', ...event, ...(typed && { text: typed }) });
    await send('Input.dispatchKeyEvent', { type: 'keyUp', ...event });
    await settle();
  }

  /** The box of the first visible element of a selector, brought into the screen */
  const boxOf = (selector) =>
    evaluate(`(() => {
      const element = [...document.querySelectorAll(${JSON.stringify(selector)})].find((candidate) => candidate.offsetWidth);
      element?.scrollIntoView({ block: 'center' });
      return element?.getBoundingClientRect().toJSON();
    })()`);

  /** The mouse over an element, at a part of its width from its left side */
  async function hover(selector, part) {
    const box = await boxOf(selector);
    await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: box.left + box.width * part, y: box.top + box.height / 2 });
  }

  /** A drag of the mouse across an element, between two parts of its width */
  async function drag(selector, from, to) {
    const box = await boxOf(selector);
    const y = box.top + box.height / 2;
    const [start, end] = [box.left + box.width * from, box.left + box.width * to];
    await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: start, y, button: 'left', clickCount: 1 });
    for (let step = 1; step <= 4; step++) await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: start + ((end - start) * step) / 4, y, button: 'left' });
    await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: end, y, button: 'left', clickCount: 1 });
    await settle();
  }

  async function doublePress(selector) {
    const box = await boxOf(selector);
    const point = { x: box.left + box.width / 2, y: box.top + box.height / 2, button: 'left' };
    for (const clickCount of [1, 2]) {
      await send('Input.dispatchMouseEvent', { type: 'mousePressed', ...point, clickCount });
      await send('Input.dispatchMouseEvent', { type: 'mouseReleased', ...point, clickCount });
    }
    await settle();
  }

  /** Two fingers that move apart on an element, from a part of its width to a larger one */
  async function pinch(selector, from, to) {
    const box = await boxOf(selector);
    const y = box.top + box.height / 2;
    const fingers = (part) => [0.5 - part / 2, 0.5 + part / 2].map((place, id) => ({ x: box.left + box.width * place, y, id }));
    await send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: fingers(from) });
    for (let step = 1; step <= 4; step++) await send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: fingers(from + ((to - from) * step) / 4) });
    await send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    await settle();
  }

  /** Gives a file to the page, as a drop on it does */
  const dropFile = (name, bytes) =>
    evaluate(`(() => {
      const data = new DataTransfer();
      data.items.add(new File([Uint8Array.from(atob(${JSON.stringify(Buffer.from(bytes).toString('base64'))}), (letter) => letter.charCodeAt(0))], ${JSON.stringify(name)}));
      document.querySelector('#page').dispatchEvent(new DragEvent('drop', { dataTransfer: data, bubbles: true, cancelable: true }));
    })()`);

  /**
   * What a user would see as broken: a page that scrolls, a control outside of the screen or under another one, a
   * text that is cut
   */
  const layoutFaults = () =>
    evaluate(`(() => {
      const faults = [];
      const [width, height] = [${width}, ${height}];
      const root = document.documentElement;
      if (root.scrollHeight > height + 1 || root.scrollWidth > width + 1) faults.push('the window scrolls: ' + root.scrollWidth + 'x' + root.scrollHeight);
      // Only a narrow page scrolls, and never sideways
      const page = document.querySelector('#page');
      if (page.scrollWidth > page.clientWidth + 1 || (width >= 900 && page.scrollHeight > page.clientHeight + 1)) faults.push('the page scrolls: ' + page.scrollWidth + 'x' + page.scrollHeight);
      const isVisible = (element) => {
        const box = element.getBoundingClientRect();
        const style = getComputedStyle(element);
        return box.width > 1 && box.height > 1 && style.visibility !== 'hidden' && +style.opacity > 0.05;
      };
      const name = (element) => (element.dataset.do ?? element.dataset.stop ?? element.className ?? element.tagName) + ' "' + element.textContent.trim().slice(0, 20) + '"';
      const scrolled = (element) => {
        const box = element.closest(width < 900 ? '#page' : '#left, #doc, .table')?.getBoundingClientRect();
        const middle = element.getBoundingClientRect().top + element.getBoundingClientRect().height / 2;
        return box && (middle < box.top || middle > box.bottom);
      };
      for (const control of document.querySelectorAll('button, select, a, summary, label.btn, st-figure')) {
        if (!isVisible(control) || scrolled(control)) continue;
        const box = control.getBoundingClientRect();
        // What a column that scrolls cuts at its edge is not outside of the screen
        const isCut = control.closest('#left, #doc, .table') !== null;
        if (box.left < -1 || box.right > width + 1 || (width >= 900 && !isCut && (box.top < -1 || box.bottom > height + 1))) faults.push('outside: ' + name(control));
        const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
        if (hit && !control.contains(hit) && !hit.contains(control)) faults.push('covered: ' + name(control) + ' by ' + name(hit));
      }
      for (const text of document.querySelectorAll('h1, h2, .btn, .go, .flag, .stop .name, .seg button, .facts dd, .facts dt')) {
        if (isVisible(text) && text.scrollWidth > text.clientWidth + 2 && getComputedStyle(text).textOverflow !== 'ellipsis') faults.push('cut: ' + name(text));
      }
      return faults;
    })()`);

  async function screenshot(file) {
    const picture = await send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(file, Buffer.from(picture.data, 'base64'));
  }

  return {
    errors,
    evaluate,
    until,
    settle,
    press,
    key,
    hover,
    drag,
    doublePress,
    pinch,
    dropFile,
    layoutFaults,
    screenshot,
    touch,
    goto: (address) => send('Page.navigate', { url: address }),
    reload: () => send('Page.reload', { ignoreCache: true }),
    back: () => evaluate('history.back()'),
    close: async () => {
      socket.close();
      await close();
    },
  };
}
