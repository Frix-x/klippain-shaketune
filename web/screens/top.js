// The bar at the top: the name of the printer, where the results come from, and the two ways to stop.

import { html, nothing } from '../vendor/lit-html.js';
import { DEMO_CASES } from '../printer/demo.js';
import { t } from '../text.js';

const LOGO = [...'Shake&Tune'];

/** @param {import('../printer/source.js').PrinterState} printer */
function printerName(printer) {
  if (printer.source === 'demo') return t('top.demo_printer');
  return printer.name ?? t(printer.source === 'file' ? 'top.file' : 'top.printer');
}

/**
 * @param {import('../app/store.js').State} state
 * @param {import('../app/actions.js').Actions} actions
 */
export function top({ printer, view }, actions) {
  const pickFile = (/** @type {Event} */ event) => {
    const input = /** @type {HTMLInputElement} */ (event.target);
    if (input.files?.[0]) actions.openFile(input.files[0]);
    input.value = '';
  };
  return html`
    <header id="top" ?data-running=${printer.run !== null}>
      <span class="logo" aria-label="Shake&amp;Tune">${LOGO.map((letter) => html`<i aria-hidden="true">${letter}</i>`)}</span>
      <span class="who" data-link=${printer.source !== 'moonraker' ? 'none' : printer.blocked?.code === 'host_not_ready' ? 'waiting' : printer.link} data-source=${printer.source}>
        <i class="dot" aria-hidden="true"></i>
        <b>${printerName(printer)}</b>
      </span>
      ${printer.source === 'demo'
        ? html`<label class="demo" title=${t('top.demo_note')}>
            <span>${t('top.demo')}</span>
            <select aria-label=${t('top.demo')} @change=${(/** @type {Event} */ event) => actions.chooseDemo(/** @type {HTMLSelectElement} */ (event.target).value)}>
              ${Object.keys(DEMO_CASES).map((name) => html`<option value=${name} ?selected=${name === view.demo}>${t(`demo.${name}`)}</option>`)}
            </select>
          </label>`
        : nothing}
      <span class="gap"></span>
      ${printer.source === 'file'
        ? html`<button class="btn quiet" data-do="close-file" @click=${actions.closeFile}>${t('top.close_file')}</button>`
        : html`<label class="btn quiet file" data-do="open-file">
            ${t('top.open_file')}
            <input type="file" accept=".stdata,.json" aria-label=${t('top.open_file_label')} @change=${pickFile} />
          </label>`}
      ${printer.run?.slot
        ? html`<button class="btn halt" data-do="stop" ?disabled=${printer.run.stopping || printer.run.step === 'starting'} @click=${actions.stop}>
            ${t(printer.run.stopping ? 'run.stopping' : 'run.stop')}
          </button>`
        : nothing}
      ${printer.hasEmergencyStop
        ? html`<button class="btn emergency" data-do="emergency-stop" title=${t('top.emergency_note')} @click=${actions.emergencyStop}>
            <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5 1h6l4 4v6l-4 4H5l-4-4V5z" /></svg>
            ${t('top.emergency')}
          </button>`
        : nothing}
    </header>
  `;
}
