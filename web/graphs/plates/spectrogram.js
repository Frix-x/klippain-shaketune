// Every moment of a test: the strength of each frequency as a colour. The bright diagonal line is the test itself;
// a vertical line is a vibration that does not follow it.

import { t } from '../../text.js';
import { levelsOf, pictureOf, drawPicture } from '../picture.js';
import { drawnAxis, endOf, visibleRange } from '../plate.js';
import { createPlot, drawCursor, drawXAxis, drawYAxis } from '../plot.js';

/** @type {import('../plate.js').Plate} */
export const spectrogram = {
  id: 'spectrogram',
  axis: 'frequency',
  draw(context, box, result, options) {
    const { freqs, times, spectrogram: map } = result.data;
    /** @type {[number, number]} */
    const full = [0, endOf(freqs)];
    const x = { ...visibleRange(full, options.zoom), unit: t('graph.hz') };
    const y = { min: 0, max: endOf(times), label: t('graph.time'), unit: t('graph.seconds') };
    const plot = createPlot(context, box, { x, y, palette: options.palette, small: options.small });
    if (map?.levels) {
      const levels = levelsOf(map);
      // The first row of the map is the start of the test, which is at the bottom of the graph
      const picture = pictureOf(map, map.columns, map.rows, (column, row) => levels[(map.rows - 1 - row) * map.columns + column]);
      drawPicture(plot, picture, { min: freqs.start - freqs.step / 2, max: endOf(freqs) + freqs.step / 2 });
    }
    drawXAxisOver(plot);
    const place = options.cursor;
    if (place !== null && place !== undefined) drawCursor(plot, place, { words: `${place.toFixed(1)} ${t('graph.hz')}` });
    return drawnAxis(plot, full);
  },
};

/** The axes of a map: their values, without a grid over the picture */
function drawXAxisOver(/** @type {import('../plot.js').Plot} */ plot) {
  const quiet = { ...plot, palette: { ...plot.palette, line: 'transparent', minor: 'transparent' } };
  drawXAxis(quiet);
  drawYAxis(quiet);
}
