// What the user must know before anything else, under the top bar: one message at a time, the most urgent first.

import { html, nothing } from '../vendor/lit-html.js';
import { failureText } from '../app/failures.js';
import { t } from '../text.js';

/**
 * @param {string} tone "alert" asks for an action, "note" only tells
 * @param {string} what
 * @param {string} todo
 * @param {unknown} [action] a button
 */
function message(tone, what, todo, action = nothing) {
  return html`<div id="banner" class=${tone} role=${tone === 'alert' ? 'alert' : 'status'}>
    <p><b>${what}</b> ${todo}</p>
    ${action}
  </div>`;
}

/**
 * @param {import('../app/store.js').State} state
 * @param {import('../app/actions.js').Actions} actions
 */
export function banner({ printer, closedEnd }, actions) {
  if (printer.versions) return message('alert', t(`versions.${printer.versions}.what`), t(`versions.${printer.versions}.do`));
  if (printer.source === 'moonraker' && printer.link === 'lost') return message('alert', t('link.lost.what'), t('link.lost.do'));
  if (printer.run && !printer.run.slot) return message('note', t('restore.running'), t('restore.wait'));
  if (printer.needsRestore && !printer.run) {
    const restore = html`<button class="btn" data-do="restore" @click=${actions.restore}>${t('restore.button')}</button>`;
    return message('alert', t('restore.what'), t('restore.do'), restore);
  }
  const failure = printer.failure ?? (printer.lastEnd !== closedEnd ? printer.lastEnd?.failure : null);
  if (failure) {
    const { what, todo } = failureText(failure);
    const unrestored = printer.lastEnd?.failure === failure && !printer.lastEnd.restored ? ` ${t('restore.not_done')}` : '';
    const close = printer.failure
      ? nothing
      : html`<button class="btn quiet" data-do="close-end" @click=${actions.closeEnd}>${t('banner.close')}</button>`;
    return message(failure.code === 'stopped' ? 'note' : 'alert', what, todo + unrestored, close);
  }
  return nothing;
}
