// The right column: one stop for each measurement, done or not. The stop of the centre is attached to it.

import { html, nothing } from '../vendor/lit-html.js';
import { MEASUREMENTS } from '../measurements/index.js';
import { progress } from '../printer/run.js';
import { SLOTS } from '../printer/source.js';
import { signOf } from '../review/signs.js';
import { t } from '../text.js';
import './figure.js';
import { signIcon } from './signs.js';

/**
 * @param {import('../app/store.js').State} state
 * @param {import('../app/actions.js').Actions} actions
 */
export function rail({ printer, view }, actions) {
  const stop = (/** @type {import('../printer/source.js').Slot} */ slot) => {
    const measured = printer.results[slot];
    const sign = signOf(slot, printer.results);
    const run = printer.run?.slot === slot ? printer.run : null;
    const measurement = MEASUREMENTS[slot];
    return html`
      <li>
        <button class="stop" data-stop=${slot} aria-current=${slot === view.stop ? 'true' : 'false'} @click=${() => actions.open(slot)}>
          <span class="name">
            ${sign === 'look' || sign === 'later' ? signIcon(sign) : nothing}
            <span class="long">${t(`slot.${slot}.name`)}</span><span class="short" aria-hidden="true">${t(`slot.${slot}.short`)}</span>
            ${measured ? html`<small>${measurement.headline(measured.result)}</small>` : nothing}
          </span>
          ${run
            ? html`<progress max="1" .value=${progress(run, performance.now())?.part ?? 0} aria-label=${t('run.progress')}></progress>`
            : measured
              ? html`<st-figure class="thumb" aria-hidden="true" .plate=${measurement.main} .result=${measured.result} .options=${{ small: true }}></st-figure>`
              : html`<span class="hole" aria-label=${t('sign.none')}></span>`}
        </button>
      </li>
    `;
  };
  return html`<nav id="rail" aria-label=${t('rail.label')}><ul>${SLOTS.map(stop)}</ul></nav>`;
}
