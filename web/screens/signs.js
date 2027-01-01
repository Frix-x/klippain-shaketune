// The signs of the measurements: one drawing and one name for each, the same everywhere.

import { svg } from '../vendor/lit-html.js';
import { t } from '../text.js';

const SHAPES = {
  look: svg`<path d="M8 1.6 15.2 14H.8z" fill="currentColor"/><path d="M8 6.2v3.6M8 11.6v.4" stroke="var(--ink)" stroke-width="1.6" stroke-linecap="round"/>`,
  later: svg`<path d="M8 2.6 14.2 13.4H1.8z" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/>`,
  good: svg`<circle cx="8" cy="8" r="7" fill="currentColor"/><path d="m4.8 8.2 2.2 2.2 4.2-4.6" fill="none" stroke="var(--ground)" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>`,
  none: svg`<circle cx="8" cy="8" r="6.3" fill="none" stroke="currentColor" stroke-width="1.3" stroke-dasharray="2.4 2.4"/>`,
};

/** @param {import('../review/signs.js').Sign} sign */
export function signIcon(sign) {
  return svg`<svg class="sign ${sign}" viewBox="0 0 16 16" role="img" aria-label=${t(`sign.${sign}`)}>${SHAPES[sign]}</svg>`;
}
