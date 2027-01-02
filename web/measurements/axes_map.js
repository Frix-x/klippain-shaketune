// The test of the sensor: its graph, its values, and the table behind them.

import { SENSOR_VARIANTS, sensor } from '../graphs/plates/sensor.js';
import { number, t } from '../text.js';

const MOVES = ['+X', '+Y', '+Z'];
/** A direction of the sensor as a word: [0, 0, -1] is "-z" */
function directionName(/** @type {number[]} */ direction) {
  const at = direction.findIndex((part) => part !== 0);
  return at < 0 ? t('fact.none') : `${direction[at] < 0 ? '−' : ''}${'xyz'[at]}`;
}

/** @type {import('./index.js').Measurement} */
export const axesMap = {
  main: sensor,
  variants: SENSOR_VARIANTS,
  hasScale: false,
  drawer: null,
  headline: (result) => result.data.axes_map,
  facts(result) {
    const { data, context } = result;
    return [
      { label: t('fact.axes_map_found'), value: data.axes_map },
      { label: t('fact.axes_map_config'), value: context?.sensor?.axes_map ?? context?.test?.current_axes_map ?? t('fact.unknown') },
      { label: t('fact.noise'), value: `${number(data.noise_level, 0)} ${t('unit.accel')}` },
    ];
  },
  // The value as it is written in a configuration: "axes_map: -z,y,x"
  lineFor: (result, finding) => (finding === 'axes_map_differs' && result.data.axes_map ? `axes_map: ${result.data.axes_map.replace(/\s/g, '')}` : null),
  advice(result) {
    const line = axesMap.lineFor?.(result, 'axes_map_differs') ?? null;
    const differs = (result.findings ?? []).some((/** @type {any} */ finding) => finding.id === 'axes_map_differs');
    return differs ? { words: t('advice.axes_map'), lines: line } : { words: t('advice.nothing'), lines: null };
  },
  tables(result) {
    return [
      {
        title: t('table.moves'),
        columns: [t('table.move'), t('table.felt_on'), t('table.angle_error')],
        rows: (result.data.movements ?? []).map((/** @type {any} */ move, /** @type {number} */ index) => [
          MOVES[index] ?? '',
          directionName(move.detected_direction),
          `${number(move.angle_error, 1)}°`,
        ]),
      },
    ];
  },
};
