// Starts the page: the sentences, the store, the printer, then the screens at each change.

import { createActions } from './app/actions.js';
import { createStore } from './app/store.js';
import { parseView } from './app/view.js';
import { createPageCore } from './compute/client.js';
import { createDemo, isDemoCase } from './printer/demo.js';
import { createMoonraker } from './printer/moonraker.js';
import { emptyState } from './printer/source.js';
import { createFrame } from './screens/frame.js';
import { page } from './screens/page.js';
import { SENTENCES_FILE, setSentences } from './text.js';
import { render } from './vendor/lit-html.js';

const calm = matchMedia('(prefers-reduced-motion: reduce)');
// The time left of a test is written again at this pace
const CLOCK_MS = 500;

/** @param {string} address of a file of the page */
async function read(address) {
  const response = await fetch(address, { cache: 'no-cache' });
  if (!response.ok) throw new Error(`${address}: ${response.status}`);
  return response;
}

/** @type {import('./printer/moonraker.js').Network} */
const network = {
  openSocket: (address) => new WebSocket(new URL(address, document.baseURI.replace(/^http/, 'ws'))),
  fetch: (address) => fetch(address, { cache: 'no-store' }),
};

/** @param {string | null} demo */
function createSource(demo) {
  if (demo === null) return createMoonraker(network);
  return createDemo(isDemoCase(demo) ? demo : 'empty', (address) => read(address).then((response) => response.json()));
}

async function start() {
  setSentences(await (await read(SENTENCES_FILE)).json());
  const store = createStore({ view: parseView(location.hash), printer: emptyState(), docs: {}, closedEnd: null, changes: {}, kept: null });
  const actions = createActions({
    store,
    core: createPageCore(),
    createSource,
    readText: (address) => read(address).then((response) => response.text()),
    history,
  });
  const frame = createFrame(document, () => calm.matches);
  const root = /** @type {HTMLElement} */ (document.getElementById('app'));
  let drawn = store.get();
  let waiting = 0;

  function draw() {
    waiting = 0;
    const before = drawn;
    drawn = store.get();
    render(page(drawn, actions), root);
    frame.place(before.view.stop !== drawn.view.stop || before.view.part !== drawn.view.part);
    const { run } = drawn.printer;
    actions.watch(run !== null && !drawn.view.part && run.slot === drawn.view.stop && document.visibilityState === 'visible');
    moveFocus(before.view.doc, drawn.view.doc);
  }

  // A page of the documentation takes the focus when it opens, and gives it back to the centre when it closes
  function moveFocus(/** @type {string | null} */ before, /** @type {string | null} */ now) {
    if ((before === null) === (now === null)) return;
    /** @type {HTMLElement | null} */ (document.querySelector(now === null ? '#stage .help' : '#doc'))?.focus();
  }

  const schedule = () => (waiting ||= requestAnimationFrame(draw));
  store.subscribe(schedule);
  addEventListener('hashchange', () => actions.readAddress(location.hash));
  addEventListener('resize', () => frame.place(false));
  document.addEventListener('visibilitychange', schedule);
  addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    // Escape first lets go a reading line that a click kept, then closes the page of the documentation
    if (store.get().kept !== null) actions.keep(null);
    else if (store.get().view.doc !== null) actions.openDoc(null);
  });
  setInterval(() => store.get().printer.run && schedule(), CLOCK_MS);
  new ResizeObserver(() => frame.place(false)).observe(root);

  actions.readAddress(location.hash);
  // The one door of the tests: what the page shows, what the printer is, and what each graph drew
  const figures = () =>
    [...document.querySelectorAll('st-figure')].map((/** @type {any} */ figure) => ({ plate: figure.plate?.id, axis: figure.drawn?.axis ?? null, cursor: figure.cursor }));
  Object.assign(globalThis, { shaketunePage: { state: store.get, figures } });
}

start();
