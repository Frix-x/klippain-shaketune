// Runs the journeys in a real browser, at two sizes, or at the six sizes with --sizes=all.
//   node tests/journeys/run.mjs [names of journeys] [--sizes=all or 1440x900,390x844] [--shots=folder] [--jobs=3]
// Each journey has its own browser and its own printer. Nothing waits for a fixed time: a step waits for what the
// page says.
import fs from 'node:fs';
import path from 'node:path';
import { openBrowser } from './browser.mjs';
import { JOURNEYS } from './journeys.mjs';
import { startPrinter } from './printer.mjs';

const SIZES = ['1440x900', '390x844', '1280x720', '1920x1080', '1180x820', '820x1180'];
const PHONE_WIDTH = 700;
const LONGEST_JOURNEY_MS = 90000;

const options = Object.fromEntries(process.argv.slice(2).filter((word) => word.startsWith('--')).map((word) => word.slice(2).split('=')));
const names = process.argv.slice(2).filter((word) => !word.startsWith('--'));
const sizes = options.sizes === 'all' ? SIZES : (options.sizes?.split(',') ?? SIZES.slice(0, 2));
const proposals = JSON.parse(fs.readFileSync(new URL('../../printer/demo/proposals.json', import.meta.url)));
if (options.shots) fs.mkdirSync(options.shots, { recursive: true });

async function runJourney(name, size) {
  const [width, height] = size.split('x').map(Number);
  const faults = [];
  const served = await startPrinter({ proposals });
  const browser = await openBrowser({ width, height, touch: width < PHONE_WIDTH, calm: name.endsWith('_calm') });
  let steps = 0;
  const journey = {
    browser,
    printer: served.printer,
    address: served.address,
    phone: width < PHONE_WIDTH,
    /** Open the page at a view, and wait for its printer */
    async open(hash) {
      await browser.goto(served.address + hash);
      await browser.until('globalThis.shaketunePage?.state().printer.link === "ready" && !!document.querySelector("#page")');
    },
    /** The end of a step: nothing moves, nothing is broken on the screen, and the page said no error */
    async step(label) {
      await browser.settle();
      for (const fault of await browser.layoutFaults()) faults.push(`${label}: ${fault}`);
      for (const error of browser.errors.splice(0)) faults.push(`${label}: ${error}`);
      steps += 1;
      if (options.shots) await browser.screenshot(path.join(options.shots, `${name}-${String(steps).padStart(2, '0')}-${label}-${size}.png`));
    },
    /** Something that must be true in the page */
    async is(label, expression) {
      if (!(await browser.evaluate(expression))) faults.push(`wrong, ${label}: ${expression}`);
    },
    /** Something that the page must end up saying */
    async becomes(label, expression) {
      await browser.until(expression, 20).catch(() => faults.push(`never, ${label}: ${expression}`));
    },
  };
  const stuck = setTimeout(() => faults.push('the journey did not end') && browser.close(), LONGEST_JOURNEY_MS);
  try {
    await JOURNEYS[name](journey);
  } catch (error) {
    faults.push(String(error.message ?? error));
  } finally {
    clearTimeout(stuck);
    await browser.close().catch(() => {});
    await served.close();
  }
  console.log(`${faults.length ? 'FAILED' : 'ok    '} ${name} ${size}, ${steps} steps`);
  for (const fault of faults) console.log(`         ${fault.slice(0, 400)}`);
  return faults.length === 0;
}

const unknown = names.filter((name) => !(name in JOURNEYS));
if (unknown.length) throw new Error(`No journey is named ${unknown.join(', ')}. They are: ${Object.keys(JOURNEYS).join(', ')}`);
const waiting = (names.length ? names : Object.keys(JOURNEYS)).flatMap((name) => sizes.map((size) => [name, size]));
let failed = 0;
const worker = async () => {
  for (let next = waiting.shift(); next; next = waiting.shift()) failed += (await runJourney(...next)) ? 0 : 1;
};
await Promise.all(Array.from({ length: Number(options.jobs ?? 3) }, worker));
process.exit(failed ? 1 : 0);
