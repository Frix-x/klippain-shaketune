// Uses the built WebAssembly module as the page does: every function, with the answers of the core tests.
// usage: node page.mjs <folder of the built module>. tools/dist.py runs it on what it builds
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const folder = path.resolve(process.argv[2]);
const core = await import(pathToFileURL(path.join(folder, 'shaketune_wasm.js')));
core.initSync({ module: fs.readFileSync(path.join(folder, 'shaketune_wasm_bg.wasm')) });

const reference = JSON.parse(fs.readFileSync(new URL('../../core/tests/references/ringing.json', import.meta.url)));
const y = { host: 'klipper', ...reference.axes.y };
const walls = { speed: 100, accel: 5000, square_corner_velocity: 5 };
const mzv = { shaper: 'mzv', freq: 36.2 };
const close = (value, expected, tolerance = 1e-6) =>
  assert.ok(Math.abs(value - expected) <= tolerance * expected, `${value}, not ${expected}`);
const thrown = (call) => {
  try {
    call();
  } catch (error) {
    return error;
  }
  assert.fail('no error');
};

assert.equal(JSON.parse(core.version()).schemas.vibrations_profile, 2);
assert.equal(thrown(() => core.analyze(new Uint8Array([1, 2, 3]), '{"kind": "belts"}')).name, 'invalid_file');
const limits = core.limits();
const floor = limits.find((limit) => limit.id === 'ringing_floor');
assert.deepEqual(floor, { id: 'ringing_floor', value: 10, unit: 'um', guess: true });

// The worst cases of the prototype of the page
for (const row of reference.cases.filter((row) => row.axis === 'y')) {
  const printed = { ...walls, speed: row.speed, accel: row.accel };
  const ringing = core.ringing(y, { shaper: row.shaper, freq: row.freq }, printed);
  close(ringing.um, row.worst);
  close(ringing.speed, row.worst_speed);
  assert.equal(ringing.shift, row.shift);
}
const ringing = core.ringing(y, mzv, walls);
assert.deepEqual([ringing.shown, ringing.hard_to_see], [18, false]);
close(core.ringing(y, mzv, walls, 1).um, reference.cases.find((row) => row.shaper === 'mzv').peaks[1]);
const error = thrown(() => core.ringing(y, mzv, { ...walls, accel: 0 }));
assert.deepEqual([error.name, error.values], ['invalid_parameter', { reason: 'accel' }]);
assert.equal(thrown(() => core.ringing({}, mzv, walls)).name, 'invalid_parameter');

// One call for the curve of a ruler
const accels = Float64Array.from({ length: 242 }, (_, index) => 1000 + index * 80);
const curve = core.ringing_curve(y, mzv, walls, undefined, 'accel', accels);
assert.ok(curve instanceof Float64Array && curve.length === 242);
close(curve[50], core.ringing(y, mzv, { ...walls, accel: accels[50] }).um, 1e-12);
const freqs = Float64Array.from({ length: 242 }, (_, index) => 20 + index * 0.25);
assert.equal(core.ringing_curve(y, mzv, walls, undefined, 'freq', freqs).length, 242);
const time = (call) => {
  const durations = Array.from({ length: 50 }, () => {
    const start = performance.now();
    call();
    return performance.now() - start;
  });
  return durations.sort((a, b) => a - b)[25].toFixed(2);
};
const curve_time = (varied, values) => time(() => core.ringing_curve(y, mzv, walls, undefined, varied, values));
console.log(`242 worst cases, acceleration: ${curve_time('accel', accels)} ms`);
console.log(`242 worst cases, frequency of the shaper: ${curve_time('freq', freqs)} ms`);
console.log(`one worst case: ${time(() => core.ringing(y, mzv, walls))} ms`);

const distances = Float64Array.from({ length: 400 }, (_, index) => index * 0.025);
const drawn = core.wall(y, mzv, { ...walls, speed: ringing.speed }, undefined, ringing.shift, distances);
close(Math.max(...drawn) - Math.min(...drawn), ringing.um, 0.01);

const shaper = core.shaper(y, mzv, walls);
close(shaper.smoothing, reference.cases.find((row) => row.shaper === 'mzv').smoothing);
close(shaper.amplitudes.reduce((sum, amplitude) => sum + amplitude), 1, 1e-12);
assert.equal(core.shaper(y, { shaper: 'none', freq: 0 }, walls).max_accel, null);
const response = core.shaper_response(y, mzv, Float64Array.of(1, 36.2, 150));
assert.ok(response[0] > 0.99 && response[1] < 0.2);
assert.equal(core.alike(18, 22, false), true);

const psd = Array.from({ length: 200 }, (_, freq) => 1 / (1 + ((freq - 36) / 3) ** 2));
const result = {
  ...y,
  freqs: { start: 0, step: 1, len: 200 },
  psd_sum: psd,
  shapers: [
    { name: 'zv', freq: 41, vibrations: 0.08, max_accel: 6500 },
    { name: 'mzv', freq: 36.2, vibrations: 0.01, max_accel: 3800 },
    { name: 'ei', freq: 44.6, vibrations: 0, max_accel: 3600 },
  ],
  recommendations: [{ purpose: 'best', shaper: 'mzv', freq: 36.2 }],
};
assert.ok(core.vibrations_left(result, mzv) < 0.05);
const filters = core.filters(result, { shaper: 'ei', freq: 44.6 }, walls);
assert.deepEqual(filters.rows.map((row) => [row.shaper, row.ringing.shown, row.tie, row.notes]), [
  ['none', 390, false, []],
  ['zv', 75, false, []],
  ['mzv', 18, true, ['advised']],
  ['ei', 22, true, ['current']],
]);
assert.equal(filters.sharpest_of_ties, 'mzv');
const advised = core.advised_filter(result, { shaper: 'none', freq: 0 });
assert.deepEqual(advised.filter, { shaper: 'mzv', freq: 36.2, damping_ratio: null });

const motors = {
  speeds: { start: 2, step: 2, len: 100 },
  vibration_metric: Array.from({ length: 100 }, (_, index) => (index >= 40 && index <= 44 ? 10 : 2)),
  quiet_speeds: [[20, 62], [120, 180]],
  noisy_speeds: [86],
};
assert.deepEqual(core.advised_speed(motors, 88), { state: 'noisy', speed: 60 });
assert.deepEqual([core.noise_at(motors, 84), core.noise_at(motors, 250)], [100, undefined]);

const question = { axes: [[y, mzv], [y, mzv]], walls };
assert.deepEqual(core.advised_accel(question), { accel: 5000, reason: 'needs_corner_errors', guide: 3800 });
const advice = core.advised_accel({ ...question, corner_errors: { before: 90, after: 60 } });
assert.deepEqual(advice, { accel: 3800, reason: 'round_above', guide: 3800 });
const compared = { ringing_y: { before: 60, after: 57, same_shaper: true }, print_time: { before: 1000, after: 1060 } };
assert.deepEqual(core.compare_settings(compared), {
  ringing_x: null,
  ringing_y: 'too_close',
  corner_error: null,
  noise: null,
  print_time: 'worse',
});
const change = core.compare_values('belts_score', 80, 83, Float64Array.of(78, 80, 82));
assert.deepEqual(change, { word: 'same', variation: 2 });
const axis_change = core.compare_axes({ peaks: 1, ringing: 18 }, { peaks: 2, ringing: 18 });
assert.deepEqual(axis_change, { word: 'worse', reason: 'new_peak' });

const curves = [45, 135].map((angle) => ({ angle, speeds: [20, 100, 200], energies: [1, 4, 2] }));
const [speeds, angles] = [{ start: 20, step: 2, len: 91 }, { start: 0, step: 0.5, len: 720 }];
const energies = core.energies_map(curves, speeds, angles);
assert.ok(energies instanceof Float32Array && energies.length === 720 * 91);
// At 45°, the first motor moves at the speed of the toolhead, and the curve of the other one is extended down to 0 mm/s
close(energies[90 * 91 + 40], 4 + 0.25, 1e-6);
const other_angles = [curves[0], { ...curves[1], angle: 90 }];
assert.equal(thrown(() => core.energies_map(other_angles, speeds, angles)).name, 'invalid_parameter');

console.log(`module: ${fs.statSync(path.join(folder, 'shaketune_wasm_bg.wasm')).size} bytes`);
console.log('The page can use the module');
