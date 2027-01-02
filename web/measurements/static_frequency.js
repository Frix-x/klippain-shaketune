// A held frequency: its graph and its values.

import { held } from '../graphs/plates/held.js';
import { number, t } from '../text.js';

/** @type {import('./index.js').Measurement} */
export const staticFrequency = {
  main: held,
  variants: [],
  hasScale: false,
  drawer: null,
  headline: (result) => (typeof result.context?.test?.frequency === 'number' ? `${number(result.context.test.frequency, 0)} ${t('graph.hz')}` : ''),
  facts(result) {
    const test = result.context?.test ?? {};
    const { times } = result.data;
    return [
      ...(typeof test.frequency === 'number' ? [{ label: t('fact.held_frequency'), value: `${number(test.frequency, 1)} ${t('graph.hz')}` }] : []),
      ...(typeof test.axis === 'string' ? [{ label: t('fact.axis'), value: test.axis.toUpperCase() }] : []),
      { label: t('fact.duration'), value: `${number(times.start + (times.len - 1) * times.step, 1)} ${t('graph.seconds')}` },
    ];
  },
  advice: () => ({ words: t('advice.held'), lines: null }),
  tables(result) {
    const { times, energy } = result.data;
    return [
      {
        title: t('table.strength'),
        columns: [t('table.moment'), t('graph.vibration')],
        rows: Array.from(energy ?? [], (value, index) => [`${number(times.start + index * times.step, 1)} ${t('graph.seconds')}`, number(/** @type {number} */ (value), 0)]),
      },
    ];
  },
};
