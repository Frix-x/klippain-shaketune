// The two sentences of a refusal or an error: what happened, and what to do.

import { hasText, t } from '../text.js';

/** @typedef {import('../compute/client.js').Failure} Failure */

/**
 * @param {Failure} failure
 * @returns {{what: string, todo: string}}
 */
export function failureText(failure) {
  const code = hasText(`error.${failure.code}.what`) ? failure.code : 'unknown';
  // The program says why the analysis of its recording failed with the code of the core
  const inner = failure.values.code;
  if (code === 'analysis_failed' && typeof inner === 'string' && hasText(`error.${inner}.what`)) {
    return failureText({ code: inner, values: /** @type {Failure['values']} */ (failure.values.values ?? {}) });
  }
  const values = /** @type {import('../text.js').Values} */ ({ ...failure.values, code: failure.code });
  return { what: t(`error.${code}.what`, values), todo: t(`error.${code}.do`, values) };
}
