// The test of the motors: the vibration at each speed with its quiet and noisy speeds, the spectrum of the two
// motors, and the vibration for every direction.

import { t } from '../../text.js';
import { HEADROOM, LINE, QUIET_ALPHA } from '../drawing.js';
import { drawPicture, pictureOf } from '../picture.js';
import { drawLegend, drawnAxis, endOf, visibleRange } from '../plate.js';
import { createPlot, curveOf, drawBand, drawCursor, drawCurve, drawMark, drawXAxis, drawYAxis, highestIn, toX, valueAt, writeFree } from '../plot.js';

/** The vibration at each speed, or at each frequency */
export const MOTORS_VARIANTS = /** @type {const} */ (['speeds', 'frequencies']);

/** The curve of one motor: its energies at the speeds that were measured, which are at regular distances */
function motorCurve(/** @type {any} */ motor) {
  const [first, second] = motor.speeds;
  return { start: first, step: second - first, values: motor.energies };
}

/** @type {import('../plate.js').Plate} */
export const motors = {
  id: 'motors',
  axis: 'speed',
  draw(context, box, result, options) {
    return options.variant === 'frequencies' && !options.small ? drawFrequencies(context, box, result, options) : drawSpeeds(context, box, result, options);
  },
};

/** The values of a curve as percents of its highest one, or of a given one */
function asPercents(/** @type {ArrayLike<number>} */ values, /** @type {number} */ highest) {
  return Array.from(values, (value) => (100 * value) / (highest || 1));
}

const highestOf = (/** @type {ArrayLike<number>} */ values) => Array.from(values).reduce((highest, value) => Math.max(highest, value), 0);

/**
 * The vibration at each speed, as the core measures it to find the quiet and the noisy speeds, in percent of the
 * noisiest speed. The curves of the two motors are at their own common scale: their shapes are compared, not their
 * heights with the first curve
 * @type {import('../plate.js').Plate['draw']}
 */
function drawSpeeds(context, box, result, options) {
  const { data } = result;
  const { palette } = options;
  /** @type {[number, number]} */
  const full = [0, endOf(data.speeds)];
  const x = { ...visibleRange(full, options.zoom), unit: t('graph.mm_per_s') };
  const metric = data.speeds_energy.vibration_metric;
  const vibration = curveOf(data.speeds, asPercents(metric, highestOf(metric)));
  const y = { min: 0, max: (highestIn([vibration], x) || 1) * HEADROOM, scale: options.scale ?? 'root', label: t('graph.vibration_percent') };
  const plot = createPlot(context, box, { x, y, palette, small: options.small });
  for (const [from, to] of data.quiet_speeds ?? []) drawBand(plot, from, to, palette.text);
  drawXAxis(plot);
  drawYAxis(plot);
  const motorColours = [palette.first, palette.second];
  const strongest = Math.max(0, ...(data.motor_energies ?? []).map((/** @type {any} */ motor) => highestOf(motor.energies)));
  const singles = (data.motor_energies ?? []).map((/** @type {any} */ motor, /** @type {number} */ index) => ({
    curve: { ...motorCurve(motor), values: asPercents(motor.energies, strongest) },
    colour: motorColours[index % 2],
    words: t('graph.motor', { angle: motor.angle }),
  }));
  if (!options.small) for (const motor of singles) drawCurve(plot, motor.curve, { colour: motor.colour, width: LINE.thin, alpha: QUIET_ALPHA });
  drawCurve(plot, vibration, { colour: palette.both, width: LINE.strong, glow: true, area: true });
  for (const speed of data.noisy_speeds ?? []) {
    drawMark(plot, speed, valueAt(vibration, speed), `${speed.toFixed(0)} ${t('graph.mm_per_s')}`, { colour: palette.mark });
  }
  if (!options.small) {
    for (const [from, to] of data.quiet_speeds ?? []) {
      if (to > x.min && from < x.max) writeFree(plot, t('graph.quiet'), toX(plot, Math.max(from, x.min)) + 6, plot.bottom - 8, { colour: palette.text });
    }
    drawLegend(plot, [{ words: t('graph.vibration_legend'), colour: palette.both }, ...singles]);
  }
  const place = options.cursor;
  if (place !== null && place !== undefined) {
    drawCursor(plot, place, { words: `${place.toFixed(0)} ${t('graph.mm_per_s')}`, values: [valueAt(vibration, place)] });
  }
  return drawnAxis(plot, full);
}

/** @type {import('../plate.js').Plate['draw']} */
function drawFrequencies(context, box, result, options) {
  const { data } = result;
  const { palette } = options;
  /** @type {[number, number]} */
  const full = [0, endOf(data.freqs)];
  const x = { ...visibleRange(full, null), unit: t('graph.hz') };
  const colours = [palette.first, palette.second];
  const profiles = (data.motor_profiles ?? []).map((/** @type {any} */ motor, /** @type {number} */ index) => ({
    curve: curveOf(data.freqs, motor.psd),
    colour: colours[index % 2],
    words: t('graph.motor', { angle: motor.angle }),
  }));
  const all = curveOf(data.freqs, data.global_motor_profile ?? []);
  const y = { min: 0, max: (highestIn([all, ...profiles.map((/** @type {any} */ one) => one.curve)], x) || 1) * HEADROOM, scale: options.scale ?? 'root', label: t('graph.power'), unit: t('graph.power_unit') };
  const plot = createPlot(context, box, { x, y, palette });
  drawXAxis(plot);
  drawYAxis(plot);
  for (const profile of profiles) drawCurve(plot, profile.curve, { colour: profile.colour });
  drawCurve(plot, all, { colour: palette.both, width: LINE.strong, glow: true, area: true });
  const resonance = data.motor_resonance;
  if (resonance) drawMark(plot, resonance.freq, valueAt(all, resonance.freq), `${resonance.freq.toFixed(0)} ${t('graph.hz')}`, { strong: true });
  drawLegend(plot, [{ words: t('graph.both_motors'), colour: palette.both }, ...profiles]);
  return { axis: null };
}

/**
 * The vibration for every direction and every speed. The core computes it from the two motors: `extra` is its
 * answer, one row for each direction with one value for each speed
 * @type {import('../plate.js').Plate}
 */
export const motorsMap = {
  id: 'motors_map',
  axis: 'speed',
  draw(context, box, result, options) {
    const { data } = result;
    const energies = /** @type {Float32Array | null} */ (options.extra ?? null);
    /** @type {[number, number]} */
    const full = [0, endOf(data.speeds)];
    const x = { ...visibleRange(full, options.zoom), unit: t('graph.mm_per_s') };
    const y = { min: 0, max: endOf(data.angles), label: t('graph.direction'), unit: t('graph.degrees') };
    const plot = createPlot(context, box, { x, y, palette: { ...options.palette, line: 'transparent', minor: 'transparent' } });
    if (energies) {
      const [columns, rows] = [data.speeds.len, data.angles.len];
      let largest = 0;
      for (const energy of energies) largest = Math.max(largest, energy);
      // As the amplitude, so that the quiet directions keep some light. The first row is 0°, at the bottom
      const picture = pictureOf(energies, columns, rows, (column, row) => 255 * Math.sqrt(energies[(rows - 1 - row) * columns + column] / largest));
      drawPicture(plot, picture, { min: data.speeds.start - data.speeds.step / 2, max: endOf(data.speeds) + data.speeds.step / 2 });
    } else {
      writeFree(plot, t('graph.computing'), (plot.left + plot.right) / 2, (plot.top + plot.bottom) / 2, { align: 'center' });
    }
    drawXAxis(plot);
    drawYAxis(plot);
    const place = options.cursor;
    if (place !== null && place !== undefined) drawCursor(plot, place, { words: `${place.toFixed(0)} ${t('graph.mm_per_s')}` });
    return drawnAxis(plot, full);
  },
};
