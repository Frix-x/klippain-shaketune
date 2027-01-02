// The simulated part, in the centre. This file is the whole seam with it: the part itself replaces what is inside
// `part()`, and nothing else of the page changes.

import { html, nothing } from '../vendor/lit-html.js';
import { examplePart } from '../graphs/plates/example_part.js';
import { t } from '../text.js';
import './figure.js';

/** What the part is made from: the ringing needs both axes, and the fine lines need the motors */
const NEEDED = /** @type {const} */ (['x', 'y', 'motors']);

/**
 * True when the part can be simulated: both axes are measured
 * @param {import('../app/store.js').State['printer']['results']} results
 */
export const hasPart = (results) => Boolean(results.x && results.y);

/**
 * @param {import('../app/store.js').State} state
 * @param {import('../app/actions.js').Actions} actions
 */
export function part({ printer }, actions) {
  const missing = NEEDED.filter((slot) => !printer.results[slot]);
  return html`
    <header>
      <h1 tabindex="-1">${t('part.name')}</h1>
      <span class="gap"></span>
      <small class="date">${t(hasPart(printer.results) ? 'part.soon' : 'part.waits')}</small>
    </header>
    <div class="announce">
      <p><b>${t('part.gives')}</b> ${t(hasPart(printer.results) ? 'part.not_yet' : 'part.needs')}</p>
      ${missing.length
        ? html`<p class="needs">
            ${missing.map((slot) => html`<button class="btn" data-part-needs=${slot} @click=${() => actions.open(slot)}>${t('part.measure', { name: t(`slot.${slot}.name`) })}</button>`)}
          </p>`
        : nothing}
    </div>
    <st-figure class="moves" role="img" aria-label=${t('part.example')} .plate=${examplePart} .result=${{}} .options=${{}}></st-figure>
  `;
}
