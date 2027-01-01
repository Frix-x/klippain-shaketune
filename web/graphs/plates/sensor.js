// The test of the sensor: what each axis of the accelerometer felt during the three moves, one after the other.

import { t } from '../../text.js';
import { HEADROOM, LINE } from '../drawing.js';
import { drawLegend, drawnAxis, visibleRange } from '../plate.js';
import { createPlot, drawBand, drawCursor, drawCurve, drawHorizontal, drawMark, drawXAxis, drawYAxis, toX, toY, writeFree } from '../plot.js';

/** The speed that the accelerometer felt, or what it measured */
export const SENSOR_VARIANTS = /** @type {const} */ (['speed', 'acceleration']);
const SENSOR_AXES = /** @type {const} */ (['x', 'y', 'z']);
const MOVES = ['+X', '+Y', '+Z'];
/** Room left between two moves, as a part of the duration of one */
const ROOM = 0.12;

/** @type {import('../plate.js').Plate} */
export const sensor = {
  id: 'sensor',
  axis: 'time',
  draw(context, box, result, options) {
    const { palette } = options;
    const movements = result.data.movements ?? [];
    const field = options.variant === 'acceleration' && !options.small ? 'accelerations' : 'velocities';
    const durations = movements.map((/** @type {any} */ move) => (move.times.len - 1) * move.times.step);
    const slot = Math.max(1e-9, ...durations) * (1 + ROOM);
    /** @type {[number, number]} */
    const full = [0, slot * Math.max(1, movements.length)];
    const x = { ...visibleRange(full, options.zoom), unit: t('graph.seconds') };
    let largest = 0;
    for (const move of movements) for (const axis of SENSOR_AXES) for (const value of move[field]?.[axis] ?? []) largest = Math.max(largest, Math.abs(value));
    const limit = (largest || 1) * HEADROOM;
    const y = { min: -limit, max: limit, label: t(`graph.${field}`), unit: t(field === 'velocities' ? 'graph.mm_per_s' : 'unit.accel') };
    const plot = createPlot(context, box, { x, y, palette, small: options.small });
    const colours = { x: palette.first, y: palette.second, z: palette.third };

    movements.forEach((/** @type {any} */ _move, /** @type {number} */ index) => drawBand(plot, index * slot, index * slot + durations[index], palette.text, 0.05));
    drawXAxis(plot);
    drawYAxis(plot);
    if (!options.small) drawHorizontal(plot, toY(plot, 0), palette.faint);
    movements.forEach((/** @type {any} */ move, /** @type {number} */ index) => {
      for (const axis of SENSOR_AXES) {
        const values = move[field]?.[axis];
        if (values) drawCurve(plot, { start: index * slot, step: move.times.step, values }, { colour: colours[axis], width: LINE.curve, glow: true });
      }
      if (options.small) return;
      writeFree(plot, MOVES[index] ?? '', toX(plot, index * slot + durations[index] / 2), plot.bottom - 8, { align: 'center', colour: palette.text, weight: 640 });
      if (field !== 'velocities' || !move.peak_velocities) return;
      // The axis of the sensor that felt the move the most, at the moment of its highest speed
      const felt = SENSOR_AXES.reduce((best, axis, at) => (Math.abs(move.peak_velocities[at]) > Math.abs(move.peak_velocities[SENSOR_AXES.indexOf(best)]) ? axis : best), SENSOR_AXES[0]);
      const at = SENSOR_AXES.indexOf(felt);
      const moment = index * slot + (move.peak_times[at] - move.times.start);
      drawMark(plot, moment, move.peak_velocities[at], `${felt} ${move.peak_velocities[at] > 0 ? '+' : '−'}${Math.abs(move.peak_velocities[at]).toFixed(0)}`, { colour: colours[felt] });
    });
    drawLegend(plot, SENSOR_AXES.map((axis) => ({ words: t('graph.sensor_axis', { axis }), colour: colours[axis] })));
    const place = options.cursor;
    if (place !== null && place !== undefined) drawCursor(plot, place, { words: `${place.toFixed(2)} ${t('graph.seconds')}` });
    return drawnAxis(plot, full);
  },
};
