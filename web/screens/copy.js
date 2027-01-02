// A line of a configuration, with the button that puts it in the clipboard.

import { html } from '../vendor/lit-html.js';
import { t } from '../text.js';

/** Put a line in the clipboard, and say so on the button that was pressed */
async function copy(/** @type {string} */ line, /** @type {HTMLElement} */ button) {
  await navigator.clipboard.writeText(line);
  button.textContent = t('doc.copied');
}

/** @param {string} lines one line or several, as they are written in a configuration */
export function copyLine(lines) {
  return html`<div class="line">
    <pre>${lines}</pre>
    <button class="btn" data-do="copy" @click=${(/** @type {Event} */ event) => copy(lines, /** @type {HTMLElement} */ (event.currentTarget))}>${t('doc.copy')}</button>
  </div>`;
}
