// The left column: what the measurements say together, then the test of the centre with its one button.

import { html, nothing } from '../vendor/lit-html.js';
import { failureText } from '../app/failures.js';
import { SLOTS } from '../printer/source.js';
import { review } from '../review/signs.js';
import { duration, fill, hasText, significant, t } from '../text.js';
import { signIcon } from './signs.js';

/** @typedef {import('../app/store.js').State} State */
/** @typedef {import('../app/actions.js').Actions} Actions */
/** @typedef {import('../printer/source.js').Slot} Slot */
/** @typedef {import('../printer/source.js').Proposal} Proposal */
/** @typedef {import('../review/signs.js').Item} Item */

/**
 * The sentence of something to look at: the one of its page, filled with its values
 * @param {Item} item
 * @param {State['docs']} docs
 */
export function itemTitle(item, docs) {
  if (!item.finding) return t(`level.${item.id}`);
  return docs[item.id]?.title ?? t('finding.loading');
}

/**
 * @param {Item} item
 * @param {State['docs']} docs
 */
export function itemSentence(item, docs) {
  const summary = item.finding && docs[item.id]?.summary;
  return summary ? fill(summary, { ...item.finding?.values, subject: item.finding?.subject }) : itemTitle(item, docs);
}

/**
 * @param {State} state
 * @param {Actions} actions
 */
function verdict({ printer, docs }, actions) {
  const { measured, look, later } = review(SLOTS, printer.results);
  const title =
    measured === 0
      ? t('verdict.nothing')
      : look.length + later.length === 0
        ? t('verdict.clear')
        : [look.length && t('verdict.look', { count: look.length }), later.length && t('verdict.later', { count: later.length })]
            .filter(Boolean)
            .join(', ');
  const line = (/** @type {Item} */ item) => html`
    <li>
      <button data-item=${`${item.slot}:${item.id}`} @click=${() => (item.finding ? actions.openFinding(item.slot, item.id) : actions.open(item.slot))}>
        ${signIcon(item.sign)}
        <span>${itemTitle(item, docs)}</span>
        <small>${t(`slot.${item.slot}.name`)}</small>
      </button>
    </li>
  `;
  return html`
    <section class="verdict" aria-labelledby="verdict-title">
      <h2 id="verdict-title">${title}</h2>
      ${look.length + later.length ? html`<ul>${[...look, ...later].map(line)}</ul>` : nothing}
    </section>
  `;
}

/**
 * @param {unknown} value a value of a test, as the program gives it
 * @returns {string}
 */
function formatValue(value) {
  if (typeof value === 'number') return significant(value, 6);
  if (Array.isArray(value)) return value.map((item) => formatValue(item?.angle ?? item)).join(', ');
  return String(value);
}

/** @param {Proposal} proposal */
function testValues({ test = { kind: '' }, reasons = {} }) {
  const label = (/** @type {string} */ name) => (hasText(`parameter.${name}`) ? t(`parameter.${name}`) : name);
  const values = Object.entries(test).filter(([name]) => name !== 'kind');
  return html`
    <details class="values">
      <summary>${t('measure.values')}</summary>
      <dl>
        ${values.map(([name, value]) => html`<div><dt>${label(name)}</dt><dd>${formatValue(value)}</dd></div>`)}
      </dl>
      <p class="soft">
        ${Object.entries(reasons).map(([name, reason]) => html`${label(name)}: ${hasText(`reason.${reason}`) ? t(`reason.${reason}`) : reason}.<br />`)}
      </p>
    </details>
  `;
}

/**
 * The test that runs: its step, and how to stop it. Its progress is in the centre
 * @param {import('../printer/run.js').Run} run
 */
function running(run) {
  return html`
    <div class="running" data-step=${run.step}>
      <p class="step">${t(run.stopping ? 'run.stopping' : `step.${run.step}`)}</p>
      <p class="soft">${t('run.stop_where')} ${run.stopSeconds ? t('run.stop_note', { seconds: significant(run.stopSeconds, 2) }) : ''}</p>
    </div>
  `;
}

/**
 * Why the button is not there, or the button
 * @param {State} state
 * @param {Actions} actions
 */
function startOf({ printer, view }, actions) {
  const slot = view.stop;
  const proposal = printer.proposals[slot];
  if (!printer.canStart) return html`<p class="soft">${t('measure.read_only')}</p>`;
  if (printer.link !== 'ready') return html`<p class="soft" role="status">${t(`link.${printer.link}.short`)}</p>`;
  if (printer.run) {
    const { slot: busy } = printer.run;
    return html`<p class="soft">${busy ? t('measure.busy', { name: t(`slot.${busy}.name`) }) : t('restore.running')}</p>`;
  }
  const refusal = printer.versions
    ? { what: t('measure.versions'), todo: '' }
    : printer.needsRestore
      ? { what: t('measure.restore_first'), todo: '' }
      : printer.blocked
        ? failureText(printer.blocked)
        : proposal?.unavailable
          ? failureText({ code: proposal.unavailable, values: proposal.values ?? {} })
          : !proposal?.test
            ? { what: t('measure.no_proposal'), todo: '' }
            : null;
  if (refusal) return html`<p class="refusal" data-refusal><b>${refusal.what}</b> ${refusal.todo}</p>`;
  const label = t(printer.results[slot] ? 'measure.again' : 'measure.start', { time: duration(proposal?.seconds ?? 0) });
  const start = (/** @type {SubmitEvent} */ event) => {
    event.preventDefault();
    const chosen = new FormData(/** @type {HTMLFormElement} */ (event.target));
    const frequency = Number(chosen.get('frequency'));
    actions.start(slot, chosen.has('frequency') ? { axis: chosen.get('axis'), frequency } : undefined);
  };
  return html`
    <form @submit=${start}>
      ${slot === 'hold' && proposal?.test ? heldChoices(proposal.test, printer.results) : nothing}
      <button class="go wide" data-do="start">${label}</button>
    </form>
    <p class="soft">${t('measure.warning')}</p>
    ${proposal ? testValues(proposal) : nothing}
  `;
}

/**
 * What only the user knows of a held frequency: the axis, and the frequency. They start at the second peak that a
 * test of an axis found, else at the values that the program proposes
 * @param {import('../printer/source.js').Test} test
 * @param {State['printer']['results']} results
 */
function heldChoices(test, results) {
  const found = /** @type {const} */ (['x', 'y']).flatMap((axis) => {
    const peak = results[axis]?.result.findings?.find((finding) => finding.id === 'two_peaks')?.values.freq;
    return peak === undefined ? [] : [{ axis, frequency: peak }];
  })[0];
  const { axis, frequency } = found ?? { axis: test.axis, frequency: Number(test.frequency) };
  return html`
    <fieldset class="choices">
      <div class="seg" role="radiogroup" aria-label=${t('measure.axis')}>
        ${['x', 'y'].map((name) => html`<label><input type="radio" name="axis" value=${name} ?checked=${name === axis} /><span>${name.toUpperCase()}</span></label>`)}
      </div>
      <label class="field">
        <input name="frequency" type="number" inputmode="decimal" step="0.1" min="1" required aria-label=${t('measure.frequency')} .value=${String(+frequency.toFixed(1))} />
        <span aria-hidden="true">${t('graph.hz')}</span>
      </label>
    </fieldset>
  `;
}

/**
 * @param {State} state
 * @param {Actions} actions
 */
function measure(state, actions) {
  const { printer, view } = state;
  const run = printer.run?.slot === view.stop ? printer.run : null;
  return html`
    <section class="card measure" aria-labelledby="measure-title">
      <h2 id="measure-title">${t(`slot.${view.stop}.name`)}</h2>
      <p class="purpose">${t(`slot.${view.stop}.purpose`)}</p>
      ${run ? running(run) : startOf(state, actions)}
    </section>
  `;
}

/**
 * @param {State} state
 * @param {Actions} actions
 */
export function left(state, actions) {
  return html`<aside id="left" aria-label=${t('left.label')}>${verdict(state, actions)}${measure(state, actions)}</aside>`;
}
