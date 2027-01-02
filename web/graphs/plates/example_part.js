// An example of what the simulated part shows: a cube seen from a corner, with the ripples that a resonance leaves
// after its edge. It is a drawing, not a result.

import { t } from '../../text.js';
import { EXAMPLE, FONT, LINE } from '../drawing.js';

/** @type {import('../plate.js').Plate} */
export const examplePart = {
  id: 'example_part',
  axis: null,
  draw(context, box, _result, { palette }) {
    const size = Math.min(box.width * EXAMPLE.part, (box.height - EXAMPLE.caption) * EXAMPLE.part);
    const [centreX, centreY] = [box.x + box.width / 2, box.y + (box.height - EXAMPLE.caption) / 2];
    // The corner of the cube that faces the eye, and the three edges that leave it
    const [across, rise] = [size * 0.43, size * 0.25];
    const height = size * 0.5;
    const front = [centreX, centreY + height / 2 + rise];
    const face = (/** @type {number} */ side) => [front, [front[0] + side * across, front[1] - rise], [front[0] + side * across, front[1] - rise - height], [front[0], front[1] - height]];
    const top = [[front[0], front[1] - height], [front[0] + across, front[1] - rise - height], [front[0], front[1] - 2 * rise - height], [front[0] - across, front[1] - rise - height]];
    const fill = (/** @type {number[][]} */ points, /** @type {number} */ alpha) => {
      context.beginPath();
      points.forEach(([x, y], index) => (index ? context.lineTo(x, y) : context.moveTo(x, y)));
      context.closePath();
      context.globalAlpha = alpha;
      context.fillStyle = palette.muted;
      context.fill();
      context.globalAlpha = 1;
    };
    fill(face(-1), 0.2);
    fill(face(1), 0.32);
    fill(top, 0.42);
    // The ripples: lines along the height of each wall, strong after the edge and fading away from it
    for (const [side, colour] of /** @type {[number, string][]} */ ([[-1, palette.first], [1, palette.second]])) {
      for (let wave = 1; wave <= EXAMPLE.waves; wave++) {
        const away = (wave / (EXAMPLE.waves + 1)) * 0.62;
        const [x, y] = [front[0] + side * across * away, front[1] - rise * away];
        context.beginPath();
        context.moveTo(x, y);
        context.lineTo(x, y - height);
        context.strokeStyle = colour;
        context.globalAlpha = 1 - wave / (EXAMPLE.waves + 1);
        context.lineWidth = LINE.strong;
        context.stroke();
      }
    }
    context.globalAlpha = 1;
    context.font = `480 ${FONT.label}px ${FONT.family}`;
    context.textAlign = 'center';
    context.fillStyle = palette.faint;
    context.fillText(t('part.example'), centreX, box.y + box.height - EXAMPLE.caption / 2);
    return { axis: null };
  },
};
