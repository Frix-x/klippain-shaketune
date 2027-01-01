// The whole page: the bar at the top, then three columns. What you want at the left, the measurement in the centre,
// the list of the measurements at the right.

import { html } from '../vendor/lit-html.js';
import { t } from '../text.js';
import { banner } from './banner.js';
import { doc } from './doc.js';
import { left } from './left.js';
import { rail } from './rail.js';
import { stage } from './stage.js';
import { top } from './top.js';

/**
 * @param {import('../app/store.js').State} state
 * @param {import('../app/actions.js').Actions} actions
 */
export function page(state, actions) {
  const carriesFile = (/** @type {DragEvent} */ event) => event.dataTransfer?.types.includes('Files');
  const drag = (/** @type {DragEvent} */ event) => {
    if (!carriesFile(event)) return;
    event.preventDefault();
    /** @type {HTMLElement} */ (event.currentTarget).toggleAttribute('data-dragging', event.type === 'dragover');
  };
  const drop = (/** @type {DragEvent} */ event) => {
    drag(event);
    const file = event.dataTransfer?.files[0];
    if (file) actions.openFile(file);
  };
  return html`
    <div id="page" ?data-doc=${state.view.doc !== null} @dragover=${drag} @dragleave=${drag} @drop=${drop}>
      <svg id="sheet" aria-hidden="true"><path /></svg>
      ${top(state, actions)} ${banner(state, actions)} ${left(state, actions)} ${stage(state, actions)} ${rail(state, actions)}
      ${doc(state, actions)}
      <div id="drop" aria-hidden="true">${t('drop.here')}</div>
    </div>
  `;
}
