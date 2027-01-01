// Measures what a user waits for: the first load of the page, and the analysis of a dropped recording.
//   node tests/journeys/measure.mjs [recording.stdata]
// It prints times and sizes, and decides nothing: a shared machine is not a measuring tool. Without a recording, it
// uses the small one of the tests; give the recording of an axis of a real printer for the real cost.
import fs from 'node:fs';
import path from 'node:path';
import { openBrowser } from './browser.mjs';
import { startPrinter } from './printer.mjs';

const RUNS = 5;
const recording = process.argv[2] ?? new URL('../fixtures/axes_map.stdata', import.meta.url);
const bytes = fs.readFileSync(recording);
const proposals = JSON.parse(fs.readFileSync(new URL('../../printer/demo/proposals.json', import.meta.url)));
const median = (values) => [...values].sort((first, second) => first - second)[Math.floor(values.length / 2)];
const SHOWN = `shaketunePage.figures().some((figure) => figure.axis && figure.axis.right - figure.axis.left > 200)`;

const served = await startPrinter({ proposals });
const loads = [];
const analyses = [];
let files = null;
try {
  for (let run = 0; run < RUNS; run++) {
    // A new browser each time: nothing is in its cache
    const browser = await openBrowser({ width: 1440, height: 900 });
    try {
      await browser.goto(`${served.address}#demo=voron&stop=y`);
      await browser.until(`globalThis.shaketunePage && ${SHOWN}`);
      // The time of the first graph is the one of the last file that it needed, on the clock of the page
      loads.push(await browser.evaluate(`Math.max(...performance.getEntriesByType('resource').map((entry) => entry.responseEnd))`));
      files ??= await browser.evaluate(`performance.getEntriesByType('resource').map((entry) => [entry.name, entry.transferSize])`);
      const start = await browser.evaluate('performance.now()');
      await browser.dropFile(path.basename(String(recording)), bytes);
      await browser.until(`shaketunePage.state().printer.source === 'file' && shaketunePage.state().printer.link === 'ready'`, 120);
      const failure = await browser.evaluate('shaketunePage.state().printer.failure');
      if (failure) throw new Error(`the recording was refused: ${failure.code}`);
      analyses.push((await browser.evaluate('performance.now()')) - start);
    } finally {
      await browser.close();
    }
  }
} finally {
  await served.close();
}

const size = files.reduce((sum, [, transferred]) => sum + transferred, 0);
console.log(`first load, to the first graph: ${Math.round(median(loads))} ms (median of ${RUNS}, local server)`);
console.log(`files of the first load: ${files.length}, ${Math.round(size / 1024)} kB without compression`);
console.log(`a dropped recording of ${(bytes.length / 1e6).toFixed(1)} MB, to its result: ${Math.round(median(analyses))} ms (median of ${RUNS}, with the start of the core the first time)`);
