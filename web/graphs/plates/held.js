// A held frequency: the strength of the vibration during the test, above the frequencies that vibrated at each moment.

import { t } from '../../text.js';
import { HEADROOM, LINE, STRIP } from '../drawing.js';
import { drawPicture, levelsOf, pictureOf } from '../picture.js';
import { drawnAxis, endOf, visibleRange } from '../plate.js';
import { createPlot, curveOf, drawCursor, drawCurve, drawXAxis, drawYAxis, highestIn, partOf, valueAt } from '../plot.js';

/** @type {import('../plate.js').Plate} */
export const held = {
  id: 'held',
  axis: 'time',
  draw(context, box, result, options) {
    const { times, freqs, energy, spectrogram: map } = result.data;
    const { palette } = options;
    /** @type {[number, number]} */
    const full = [0, endOf(times)];
    const x = { ...visibleRange(full, options.zoom), unit: t('graph.seconds') };
    const strength = curveOf(times, energy ?? []);
    const y = { min: 0, max: (highestIn([strength], x) || 1) * HEADROOM, label: t('graph.vibration') };
    const whole = createPlot(context, box, { x, y, palette, small: options.small });
    const hasMap = !options.small && map?.levels && whole.bottom - whole.top >= STRIP.least;
    const split = whole.top + (whole.bottom - whole.top) * 0.42;
    const plot = hasMap ? partOf(whole, whole.top, split - 26, y) : whole;
    drawXAxis(plot, { labels: !hasMap });
    drawYAxis(plot);
    drawCurve(plot, strength, { colour: palette.first, width: LINE.strong, glow: true, area: true });
    if (hasMap) {
      const lower = partOf({ ...whole, palette: { ...palette, line: 'transparent', minor: 'transparent' } }, split, whole.bottom, {
        min: 0,
        max: endOf(freqs),
        label: t('graph.frequency'),
        unit: t('graph.hz'),
      });
      const levels = levelsOf(map);
      // A row of the map is a moment and a column a frequency: here time goes across, and the low frequencies are at the bottom
      const picture = pictureOf(map, map.rows, map.columns, (column, row) => levels[column * map.columns + (map.columns - 1 - row)]);
      drawPicture(lower, picture, { min: times.start - times.step / 2, max: endOf(times) + times.step / 2 });
      drawXAxis(lower);
      drawYAxis(lower);
    }
    const place = options.cursor;
    if (place !== null && place !== undefined) {
      drawCursor(plot, place, { words: `${place.toFixed(1)} ${t('graph.seconds')}`, values: [valueAt(strength, place)] });
    }
    return drawnAxis(whole, full);
  },
};
