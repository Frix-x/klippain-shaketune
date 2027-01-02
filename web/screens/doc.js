// A page of the documentation, beside the graph that it explains.

import { html, nothing } from '../vendor/lit-html.js';
import { parse } from '../vendor/marked.js';
import { MEASUREMENTS } from '../measurements/index.js';
import { itemsOf } from '../review/signs.js';
import { t } from '../text.js';
import { copyLine } from './copy.js';
import { itemSentence } from './left.js';

/**
 * @param {import('../app/store.js').State} state
 * @param {import('../app/actions.js').Actions} actions
 */
export function doc({ view, docs, printer }, actions) {
  if (view.doc === null) return nothing;
  const page = docs[view.doc];
  const measured = printer.results[view.stop];
  const item = measured && itemsOf(view.stop, measured).find((found) => found.id === view.doc);
  const line = item && measured ? (MEASUREMENTS[view.stop].lineFor?.(measured.result, item.id) ?? null) : null;
  // The pages are the ones of this repository, so their HTML is shown as it is
  const body = page ? html`<div class="text" .innerHTML=${parse(page.body)}></div>` : nothing;
  return html`
    <aside id="doc" aria-labelledby="doc-title" tabindex="-1">
      <header>
        <h2 id="doc-title">${page?.title ?? t(page === null ? 'doc.missing' : 'doc.loading')}</h2>
        <button class="btn" data-do="close-doc" @click=${() => actions.openDoc(null)}>${t('doc.close')}</button>
      </header>
      ${item ? html`<p class="lead">${itemSentence(item, docs)}</p>` : nothing}
      ${line ? copyLine(line) : nothing}
      ${view.doc === 'two_peaks' ? html`<button class="btn" data-do="find-what-moves" @click=${() => actions.open('hold')}>${t('doc.find_what_moves')}</button>` : nothing}
      ${body}
    </aside>
  `;
}
