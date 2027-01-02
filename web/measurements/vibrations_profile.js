// The test of the motors: its graphs, its values, and the table behind them.

import { MOTORS_VARIANTS, motors, motorsMap } from '../graphs/plates/motors.js';
import { number, t } from '../text.js';

const speed = (/** @type {number} */ value) => `${number(value, 0)} ${t('graph.mm_per_s')}`;
const range = (/** @type {[number, number]} */ [from, to]) => `${number(from, 0)} – ${speed(to)}`;

/** @type {import('./index.js').Measurement} */
export const vibrationsProfile = {
  main: motors,
  variants: MOTORS_VARIANTS,
  hasScale: true,
  drawer: {
    plate: motorsMap,
    title: 'drawer.directions',
    note: 'drawer.directions_note',
    // The result does not store the energies of each direction: the core makes them again from the two motors
    prepare: (result, core) => core.energiesMap(result.data.motor_energies, result.data.speeds, result.data.angles),
  },
  headline: (result) => `${number(result.data.symmetry, 0)}%`,
  facts(result) {
    const { data } = result;
    return [
      { label: t('fact.motors_alike'), value: `${number(data.symmetry, 0)}%` },
      { label: t('fact.quiet_speeds'), value: (data.quiet_speeds ?? []).map(range).join(', ') || t('fact.none') },
      ...(data.motor_resonance ? [{ label: t('fact.motors_resonance'), value: `${number(data.motor_resonance.freq, 0)} ${t('graph.hz')}` }] : []),
    ];
  },
  advice(result) {
    const quiet = (result.data.quiet_speeds ?? []).map(range).join(', ');
    return { words: quiet ? t('advice.quiet_speeds', { speeds: quiet }) : t('advice.no_quiet_speed'), lines: null };
  },
  tables(result) {
    const { data } = result;
    return [
      { title: t('fact.quiet_speeds'), columns: [t('table.from'), t('table.to')], rows: (data.quiet_speeds ?? []).map(([from, to]) => [speed(from), speed(to)]) },
      { title: t('table.noisy_speeds'), columns: [t('table.speed')], rows: (data.noisy_speeds ?? []).map((/** @type {number} */ noisy) => [speed(noisy)]) },
    ];
  },
};
