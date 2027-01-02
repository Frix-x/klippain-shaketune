// The test that runs, in the centre: what is measured now, how far the test is, and the time left.

import { html, nothing } from '../vendor/lit-html.js';
import { progress } from '../printer/run.js';
import { clock, t } from '../text.js';

/**
 * What the program measures now, from the subject that it gives: an axis, a belt, or a speed in a direction
 * @param {import('../printer/run.js').Run} run
 */
function measuredNow({ subject }) {
  const value = /** @type {any} */ (subject?.value);
  if (subject?.type === 'axis') return t('measuring.axis', { axis: String(value).toUpperCase() });
  if (subject?.type === 'belt') return t('measuring.belt', { name: String(value).toUpperCase() });
  if (subject?.type === 'speed') return t('measuring.speed', { speed: value?.speed, angle: value?.angle });
  return t('step.measuring');
}

/**
 * The frequency that a sweep shakes at now: its first frequency, and its pace for the time recorded so far. Null for
 * a test that is not a sweep, or whose values the page did not see
 * @param {import('../printer/run.js').Run} run
 * @param {import('../printer/source.js').Test | undefined} test
 */
export function excitedNow(run, test) {
  const first = test?.min_freq;
  const pace = test?.hz_per_sec;
  return run.live && typeof first === 'number' && typeof pace === 'number' ? first + pace * run.live.now.seconds : null;
}

/** @param {import('../printer/run.js').Run} run */
export function runStrip(run) {
  const state = progress(run, performance.now());
  const isMeasuring = run.step === 'measuring' && !run.stopping;
  const place = isMeasuring && run.measurement && run.measurement.count > 1 ? t('run.measurement', run.measurement) : '';
  return html`
    <div class="now" role="status" data-step=${run.step}>
      <p>
        <b>${run.stopping ? t('run.stopping') : isMeasuring ? measuredNow(run) : t(`step.${run.step}`)}</b>
        ${place ? html`<span>${place}</span>` : nothing}
        <span class="left">${state ? t('run.left', { time: clock(state.left) }) : t('run.wait')}</span>
      </p>
      <progress max="1" .value=${state?.part ?? 0} aria-label=${t('run.progress')}></progress>
    </div>
  `;
}
