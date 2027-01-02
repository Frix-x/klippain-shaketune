// The test of the belts: its graphs, its values, and the table behind them.

import { belts as beltsPlate, beltsCross } from '../graphs/plates/belts.js';
import { number, significant, t } from '../text.js';

const hz = (/** @type {number} */ value) => `${number(value, 1)} ${t('graph.hz')}`;
const frequencyAt = (/** @type {any} */ data, /** @type {number} */ index) => data.freqs.start + index * data.freqs.step;
/** The highest peak of a belt */
const mainPeak = (/** @type {any} */ belt) => [...(belt.peaks ?? [])].sort((first, second) => belt.psd[second] - belt.psd[first])[0];

/** @type {import('./index.js').Measurement} */
export const belts = {
  main: beltsPlate,
  variants: [],
  hasScale: true,
  drawer: { plate: beltsCross, title: 'drawer.belts_cross', note: 'drawer.belts_cross_note', prepare: null },
  headline: (result) => `${number(result.data.comparison.score, 0)}%`,
  facts(result) {
    const { data } = result;
    const { comparison } = data;
    return [
      { label: t('fact.belts_score'), value: `${number(comparison.score, 0)}% · ${t(`belts_level.${comparison.score_level}`)}` },
      ...(data.belts ?? [])
        .filter((/** @type {any} */ belt) => mainPeak(belt) !== undefined)
        .map((/** @type {any} */ belt) => ({ label: t('fact.belt_peak', { name: belt.belt.toUpperCase() }), value: hz(frequencyAt(data, mainPeak(belt))) })),
      { label: t('fact.stronger_belt'), value: comparison.stronger_belt ? comparison.stronger_belt.toUpperCase() : t('fact.none') },
    ];
  },
  advice: (result) => ({ words: t('advice.belts', { score: number(result.data.comparison.score, 0), level: t(`belts_level.${result.data.comparison.score_level}`) }), lines: null }),
  tables(result) {
    const { data } = result;
    return [
      {
        title: t('table.paired_peaks'),
        columns: (data.belts ?? []).map((/** @type {any} */ belt) => t('graph.belt', { name: belt.belt.toUpperCase() })),
        rows: (data.paired_peaks ?? []).map((/** @type {any} */ pair) => pair.positions.map((/** @type {number} */ index) => hz(frequencyAt(data, index)))),
      },
      {
        title: t('table.comparison'),
        columns: [t('table.value'), ''],
        rows: [
          [t('fact.belts_score'), `${number(data.comparison.score, 1)}%`],
          [t('table.strength_ratio'), significant(data.comparison.strength_ratio, 3)],
        ],
      },
    ];
  },
};
