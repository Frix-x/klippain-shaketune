// Every graph of every test, drawn on a canvas that remembers its words: on the results of a real printer, at every
// choice of the page, and on a result that an older core wrote.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { SCALES } from '../app/view.js';
import * as drawing from '../graphs/drawing.js';
import { visibleRange } from '../graphs/plate.js';
import { live } from '../graphs/plates/live.js';
import { createPlot, valueAt } from '../graphs/plot.js';
import { MEASUREMENTS } from '../measurements/index.js';
import { SLOTS } from '../printer/source.js';
import { PALETTE, createContext, installOffscreenCanvas } from './canvas.mjs';
import { WEB, demoResult, loadCore, needsBuiltCore, sourceFiles, useSentences } from './helpers.mjs';

useSentences();
installOffscreenCanvas();
const BOX = { x: 0, y: 0, width: 900, height: 520 };
const results = Object.fromEntries(SLOTS.map((slot) => [slot, demoResult(slot)]));

function draw(plate, result, options = {}, box = BOX) {
  const context = createContext();
  const drawn = plate.draw(context, box, result, { palette: PALETTE, ...options });
  return { drawn, words: context.words, calls: context.calls };
}

test('the graph of each test says what the core found', () => {
  const wordsOf = (slot, options) => draw(MEASUREMENTS[slot].main, results[slot], options).words;
  assert.ok(['35.6 Hz', '58.4 Hz', 'with MZV', 'peaks count above'].every((words) => wordsOf('y').includes(words)));
  assert.ok(['sensor x', 'sensor y', 'sensor z'].every((words) => wordsOf('y', { variant: 'axes' }).includes(words)));
  assert.ok(['A 51.7', 'B 52.9', 'Belt A', 'B stronger'].every((words) => wordsOf('belts').includes(words)), wordsOf('belts'));
  assert.ok(['44 mm/s', '48 mm/s', '76 mm/s', '96 mm/s', 'quiet'].every((words) => wordsOf('motors').includes(words)));
  assert.ok(wordsOf('motors', { variant: 'frequencies' }).includes('241 Hz'));
  assert.ok(['+X', '+Y', '+Z', 'z −80', 'y +83'].every((words) => wordsOf('sensor').includes(words)), wordsOf('sensor'));
  assert.ok(wordsOf('hold').some((words) => words.startsWith('Frequency')));
});

test('every graph is drawn at every choice of the page, and says which part of its axis it shows', () => {
  for (const slot of SLOTS) {
    const { main, variants, drawer } = MEASUREMENTS[slot];
    const whole = draw(main, results[slot]).drawn.axis;
    for (const variant of variants.length ? variants : [null]) {
      for (const scale of SCALES) draw(main, results[slot], { variant, scale, cursor: whole ? (whole.min + whole.max) / 2 : null });
    }
    if (whole) {
      const [from, to] = [whole.full[0] + (whole.full[1] - whole.full[0]) / 4, whole.full[1] / 2];
      const zoomed = draw(main, results[slot], { zoom: [from, to] }).drawn.axis;
      assert.deepEqual([zoomed.min, zoomed.max, zoomed.full], [from, to, whole.full], slot);
      assert.ok(whole.right - whole.left > 700 && whole.left > 30, slot);
    }
    const small = draw(main, results[slot], { small: true }, { x: 0, y: 0, width: 180, height: 80 });
    assert.deepEqual(small.words, [], `the small picture of ${slot} has no words`);
    if (drawer) draw(drawer.plate, results[slot], { extra: null });
  }
});

test('no two texts of a graph are written on each other, at any size', () => {
  const sizes = [[1100, 640], [900, 520], [620, 380], [560, 240], [360, 320], [340, 220]];
  const faults = [];
  for (const slot of SLOTS) {
    const { main, variants, drawer } = MEASUREMENTS[slot];
    const plates = [...(variants.length ? variants : [null]).map((variant) => [main, variant]), ...(drawer ? [[drawer.plate, null]] : [])];
    for (const [plate, variant] of plates) {
      for (const [width, height] of sizes) {
        const context = createContext();
        plate.draw(context, { x: 0, y: 0, width, height }, results[slot], { palette: PALETTE, variant, extra: null });
        const { boxes } = context;
        boxes.forEach((first, index) => {
          for (const second of boxes.slice(index + 1)) {
            const apart = first.right <= second.left || second.right <= first.left || first.bottom <= second.top || second.bottom <= first.top;
            if (!apart) faults.push(`${plate.id} ${variant ?? ''} ${width}x${height}: "${first.text}" on "${second.text}"`);
          }
        });
      }
    }
  }
  assert.deepEqual(faults, []);
});

test('a test that runs is drawn on the axes of its result, also from a frame that says little', () => {
  const freqs = results.belts.data.freqs;
  const [first, second] = results.belts.data.belts.map((belt) => ({ measurement: `belt_${belt.belt}`, subject: { type: 'belt', value: belt.belt }, seconds: 30, freqs, psd: belt.psd }));
  const drawn = draw(live, { now: second, before: first, highest: Math.max(...first.psd) }, { extra: 35 });
  assert.ok(['Belt A', 'Belt B', 'now, about 35 Hz', '200 Hz'].every((words) => drawn.words.includes(words)), drawn.words);
  // What the stand-in of the tests of the component sends: no subject, and no frequency that is known
  draw(live, { now: { measurement: 'axis_x', seconds: 1, freqs: { start: 0, step: 0.5, len: 400 }, psd: Array(400).fill(0.125) }, before: null, highest: 0.125 }, {});
});

test('the graphs of one test share their axis, so that they zoom and read together', () => {
  assert.equal(MEASUREMENTS.y.drawer.plate.axis, MEASUREMENTS.y.main.axis);
  assert.equal(MEASUREMENTS.motors.drawer.plate.axis, MEASUREMENTS.motors.main.axis);
  // One belt against the other has no axis of frequencies, and still reads them: at the point of the curve
  const cross = MEASUREMENTS.belts.drawer.plate;
  assert.equal(cross.axis, MEASUREMENTS.belts.main.axis);
  const read = draw(cross, results.belts, { cursor: 51.7 });
  assert.ok(read.words.includes('51.7 Hz') && read.drawn.axis === null);
  const { psd } = results.belts.data.belts[0];
  const highest = psd.indexOf(Math.max(...psd));
  const frequency = highest * results.belts.data.freqs.step;
  // The highest point of both belts is at the top right of the graph
  assert.ok(Math.abs(read.drawn.pick(BOX.width - 30, 40) - frequency) < 3, `${read.drawn.pick(BOX.width - 30, 40)} is not near ${frequency}`);
  assert.deepEqual(visibleRange([0, 200], [20, 80]), { min: 20, max: 80 });
  assert.deepEqual(visibleRange([0, 200], [150, 900]), { min: 150, max: 200 });
  assert.deepEqual(visibleRange([0, 200], [300, 400]), { min: 0, max: 200 });
});

test('the map of the motors is drawn from what the core computes', { skip: needsBuiltCore }, async () => {
  const { drawer } = MEASUREMENTS.motors;
  const extra = await drawer.prepare(results.motors, await loadCore());
  assert.equal(extra.length, results.motors.data.speeds.len * results.motors.data.angles.len);
  assert.ok(draw(drawer.plate, results.motors, { extra }).calls.includes('drawImage'));
  assert.ok(draw(drawer.plate, results.motors, { extra: null }).words.includes('Computing…'));
});

test('a result without the fields that came later is still drawn, with its values', () => {
  const newer = {
    y: ['findings', 'data.effect_peaks', 'data.resonances', 'data.constant_tone', 'data.recommendations', 'data.main_peak', 'context'],
    belts: ['findings', 'data.paired_peaks', 'data.comparison.good_zone', 'data.comparison.stronger_belt', 'context'],
    motors: ['findings', 'data.quiet_speeds', 'data.noisy_speeds', 'data.motor_resonance', 'data.motor_energies', 'context'],
    sensor: ['findings', 'context', 'data.noise'],
    hold: ['findings', 'context', 'data.energy'],
  };
  for (const [slot, fields] of Object.entries(newer)) {
    const result = structuredClone(results[slot]);
    for (const field of fields) {
      const names = field.split('.');
      const holder = names.slice(0, -1).reduce((part, name) => part[name], result);
      delete holder[names.at(-1)];
    }
    const { main, variants, drawer, facts, tables, headline } = MEASUREMENTS[slot];
    for (const variant of variants.length ? variants : [null]) draw(main, result, { variant });
    draw(main, result, { small: true });
    if (drawer) draw(drawer.plate, result);
    assert.ok(facts(result).every((fact) => fact.label && typeof fact.value === 'string'), slot);
    assert.ok(Array.isArray(tables(result)) && typeof headline(result) === 'string', slot);
  }
});

test('the values beside a graph and behind it are the ones of the result', () => {
  const factsOf = (slot) => Object.fromEntries(MEASUREMENTS[slot].facts(results[slot]).map((fact) => [fact.label, fact.value]));
  assert.deepEqual(factsOf('y'), { Resonance: '35.6 Hz', 'Damping ratio': '0.082', 'Advised input shaper': 'MZV 35.6 Hz', 'Highest acceleration': '3,700 mm/s²' });
  assert.equal(factsOf('belts')['Belts score'], '94% · excellent');
  assert.deepEqual([factsOf('sensor')['axes_map found'], factsOf('sensor')['In the configuration']], ['-z, y, x', 'x,y,z']);
  assert.equal(factsOf('motors')['Motors alike'], '99%');
  assert.equal(factsOf('hold')['Held frequency'], '25.0 Hz');
  const [peaks, shapers] = MEASUREMENTS.y.tables(results.y);
  assert.deepEqual(peaks.rows.map((row) => row[0]), ['35.6 Hz', '58.4 Hz']);
  assert.deepEqual([shapers.rows.length, shapers.rows[1]], [5, ['MZV 35.6 Hz', '0.1%', '0.161 mm', '3,700 mm/s²']]);
  assert.deepEqual(SLOTS.map((slot) => MEASUREMENTS[slot].headline(results[slot])), ['-z, y, x', '94%', '50.9 Hz', '35.6 Hz', '99%', '25 Hz']);
});

test('a drawn curve goes through every measured point, and adds no peak between two of them', () => {
  const curve = { start: 10, step: 2, values: [0, 1, 5, 5, 2, 9] };
  curve.values.forEach((value, index) => assert.equal(valueAt(curve, 10 + index * 2), value));
  for (let place = 10; place < 20; place += 0.1) {
    const index = Math.min(4, Math.floor((place - 10) / 2));
    const [low, high] = [Math.min(curve.values[index], curve.values[index + 1]), Math.max(curve.values[index], curve.values[index + 1])];
    assert.ok(valueAt(curve, place) >= low - 1e-9 && valueAt(curve, place) <= high + 1e-9, `at ${place}`);
  }
  assert.deepEqual([valueAt(curve, 0), valueAt(curve, 99)], [0, 9]);
});

test('a graph leaves the room of its axes, less on a narrow screen and none for a small picture', () => {
  const setup = { x: { min: 0, max: 1 }, y: { min: 0, max: 1 }, palette: PALETTE };
  const roomOf = (width, small) => {
    const plot = createPlot(createContext(), { x: 0, y: 0, width, height: 300 }, { ...setup, small });
    return [plot.top, width - plot.right, 300 - plot.bottom, plot.left];
  };
  assert.deepEqual([roomOf(900), roomOf(360), roomOf(180, true)], [drawing.PADDING.wide, drawing.PADDING.narrow, drawing.PADDING.small]);
});

test('the colours of the graphs are tokens of the style sheet, and the colour map is inferno', () => {
  const tokens = fs.readFileSync(path.join(WEB, 'style/tokens.css'), 'utf8');
  for (const token of Object.values(drawing.PALETTE_TOKENS)) assert.ok(tokens.includes(`${token}:`), token);
  const palette = drawing.readPalette({ getPropertyValue: (name) => ` ${name} ` });
  assert.equal(palette.mark, '--yellow');
  const levels = drawing.colourLevels(drawing.INFERNO);
  assert.deepEqual([[...levels.subarray(0, 4)], [...levels.subarray(255 * 4)]], [[0, 0, 4, 255], [252, 255, 164, 255]]);
  // No colour is written in the code of the graphs, outside of the file of the drawing limits
  const others = sourceFiles('graphs').filter((file) => !file.endsWith('drawing.js'));
  const coloured = others.filter((file) => /#[0-9a-f]{3,8}\b|rgba?\(/i.test(fs.readFileSync(path.join(WEB, file), 'utf8')));
  assert.deepEqual(coloured, []);
});
