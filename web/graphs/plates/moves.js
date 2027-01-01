// The moves of a test that was not made yet: the bed seen from above, and the lines that the toolhead will follow.

import { t } from '../../text.js';
import { FONT, LINE, MOVES } from '../drawing.js';

/** The directions of each test on the bed, in degrees from +X, with the place of their colour */
function directionsOf(/** @type {any} */ test) {
  if (test.kind === 'axes_map') return [[0, 0], [90, 1]];
  if (test.kind === 'belts') return [[45, 0], [135, 1]];
  if (test.kind === 'vibrations_profile') return (test.angles ?? [{ angle: 45 }, { angle: 135 }]).map((/** @type {any} */ one, /** @type {number} */ index) => [one.angle, index]);
  return [[test.axis === 'y' ? 90 : 0, test.axis === 'y' ? 1 : 0]];
}

/**
 * `test` is a test as the program proposes it, or only its kind and its axis
 * @type {import('../plate.js').Plate}
 */
export const moves = {
  id: 'moves',
  axis: null,
  draw(context, box, test, { palette }) {
    const size = Math.min(box.width, box.height - 2 * MOVES.caption) * MOVES.part;
    const [centreX, centreY] = [box.x + box.width / 2, box.y + box.height / 2 - MOVES.caption / 2];
    const [left, top] = [centreX - size / 2, centreY - size / 2];
    context.strokeStyle = palette.line;
    context.lineWidth = LINE.thin;
    for (let index = 0; index <= MOVES.cells; index++) {
      const offset = (size * index) / MOVES.cells;
      context.strokeRect(left + offset, top, 0, size);
      context.strokeRect(left, top + offset, size, 0);
    }
    const colours = [palette.first, palette.second];
    const reach = size * MOVES.reach;
    // Only the test of the sensor goes one way: the other ones go back and forth
    const isOneWay = test.kind === 'axes_map';
    for (const [angle, place] of directionsOf(test)) {
      const [across, up] = [Math.cos((angle * Math.PI) / 180), -Math.sin((angle * Math.PI) / 180)];
      context.strokeStyle = context.fillStyle = colours[place % colours.length];
      context.lineWidth = LINE.strong + 1;
      context.beginPath();
      context.moveTo(centreX - (isOneWay ? 0 : across * reach), centreY - (isOneWay ? 0 : up * reach));
      context.lineTo(centreX + across * reach, centreY + up * reach);
      context.stroke();
      for (const side of isOneWay ? [1] : [1, -1]) drawHead(context, centreX + side * across * reach, centreY + side * up * reach, side * across, side * up);
    }
    context.beginPath();
    context.arc(centreX, centreY, MOVES.dot, 0, 2 * Math.PI);
    context.fillStyle = palette.text;
    context.fill();
    context.font = `480 ${FONT.label + 1}px ${FONT.family}`;
    context.textAlign = 'center';
    context.fillStyle = palette.muted;
    context.fillText(t('graph.moves'), centreX, top + size + MOVES.caption);
    return { axis: null };
  },
};

/** The head of an arrow at a point, along a direction */
function drawHead(/** @type {CanvasRenderingContext2D} */ context, /** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ across, /** @type {number} */ up) {
  const length = MOVES.head;
  context.beginPath();
  context.moveTo(x + across * length, y + up * length);
  context.lineTo(x - up * length * 0.6, y + across * length * 0.6);
  context.lineTo(x + up * length * 0.6, y - across * length * 0.6);
  context.closePath();
  context.fill();
}
