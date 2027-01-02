// The test of an axis: its graphs, its values, and the table behind them.

import { spectrogram } from '../graphs/plates/spectrogram.js';
import { SPECTRUM_VARIANTS, advisedShaper, mainFrequency, spectrum } from '../graphs/plates/spectrum.js';
import { number, significant, t } from '../text.js';

const hz = (/** @type {number} */ value) => `${number(value, 1)} ${t('graph.hz')}`;
const shaperName = (/** @type {{name: string, freq: number}} */ shaper) => `${shaper.name.toUpperCase()} ${hz(shaper.freq)}`;

/** @type {import('./index.js').Measurement} */
export const inputShaper = {
  main: spectrum,
  variants: SPECTRUM_VARIANTS,
  hasScale: true,
  drawer: { plate: spectrogram, title: 'drawer.spectrogram', note: 'drawer.spectrogram_note', prepare: null },
  headline: (result) => hz(mainFrequency(result.data)),
  facts(result) {
    const { data } = result;
    const shaper = advisedShaper(data);
    return [
      { label: t('fact.resonance'), value: hz(mainFrequency(data)) },
      { label: t('fact.damping_ratio'), value: number(data.damping_ratio, 3) },
      ...(shaper
        ? [
            { label: t('fact.advised_shaper'), value: shaperName(shaper) },
            { label: t('fact.max_accel'), value: `${significant(shaper.max_accel, 2)} ${t('unit.accel')}` },
          ]
        : []),
    ];
  },
  // The core says which input shaper to use. The page does not know the one of the printer: it asks as for none
  prepareAdvice(result, core) {
    const { data } = result;
    const axis = { host: data.host, damping_ratio: data.damping_ratio, resonances: data.resonances?.list ?? [] };
    const measured = { freqs: data.freqs, psd_sum: data.psd_sum, shapers: data.shapers, recommendations: data.recommendations };
    return core.advisedFilter({ ...axis, ...measured }, { shaper: 'none', freq: 0 });
  },
  advice(result, advice) {
    const axis = result.data.subject?.value;
    if (!advice?.filter || !axis) return { words: t('advice.shaper_wait'), lines: null };
    const { shaper, freq, damping_ratio: damping } = advice.filter;
    const lines = [`shaper_type_${axis}: ${shaper}`, `shaper_freq_${axis}: ${number(freq, 1)}`, `damping_ratio_${axis}: ${number(damping ?? result.data.damping_ratio, 3)}`];
    return { words: t('advice.shaper'), lines: lines.join('\n') };
  },
  tables(result) {
    const { data } = result;
    const power = (/** @type {number} */ index) => significant(data.psd_sum[index], 3);
    return [
      {
        title: t('table.peaks'),
        columns: [t('table.frequency'), t('table.power')],
        rows: (data.effect_peaks ?? []).map((/** @type {any} */ peak) => [hz(peak.freq), power(peak.index)]),
      },
      {
        title: t('table.shapers'),
        columns: [t('table.shaper'), t('table.vibrations_left'), t('table.smoothing'), t('table.max_accel')],
        rows: (data.shapers ?? []).map((/** @type {any} */ shaper) => [
          shaperName(shaper),
          `${number(shaper.vibrations * 100, 1)}%`,
          `${number(shaper.smoothing, 3)} mm`,
          `${significant(shaper.max_accel, 2)} ${t('unit.accel')}`,
        ]),
      },
    ];
  },
};
