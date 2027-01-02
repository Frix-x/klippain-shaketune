// The left column: what the measurements say together, then the test of the centre with its one button.

import { html, nothing } from '../vendor/lit-html.js';
import { failureText } from '../app/failures.js';
import { SLOTS } from '../printer/source.js';
import { MEASUREMENTS } from '../measurements/index.js';
import { GOALS, GOAL_ORDER, goalOf, goalSign } from '../review/goals.js';
import { openItemsOf, review } from '../review/signs.js';
import { duration, fill, hasText, significant, t } from '../text.js';
import { copyLine } from './copy.js';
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
  // As it is typed: no separator of thousands
  if (typeof value === 'number') return String(+value.toPrecision(6));
  if (Array.isArray(value)) return value.map((item) => formatValue(item?.angle ?? item)).join(', ');
  return String(value);
}

/**
 * The value that a field holds, or undefined when it is not one: a number, or the three numbers of a place
 * @param {string} text
 * @param {unknown} proposed
 */
function readValue(text, proposed) {
  if (typeof proposed === 'string') return text.trim() || undefined;
  const numbers = text.split(',').map((part) => Number(part.trim()));
  if (text.trim() === '' || numbers.some((one) => !Number.isFinite(one))) return undefined;
  return Array.isArray(proposed) ? (numbers.length === proposed.length ? numbers : undefined) : numbers.length === 1 ? numbers[0] : undefined;
}

/**
 * The values of a test: each one can be changed, and the program is what accepts it or not
 * @param {State} state
 * @param {Actions} actions
 * @param {Slot} slot
 * @param {Proposal} proposal
 */
function testValues({ changes, printer }, actions, slot, { test = { kind: '' }, reasons = {} }) {
  const label = (/** @type {string} */ name) => (hasText(`parameter.${name}`) ? t(`parameter.${name}`) : name);
  const changed = changes[slot] ?? {};
  // What only the user says of a held frequency has its own fields above
  const hidden = slot === 'hold' ? ['kind', 'axis', 'frequency'] : ['kind'];
  const values = Object.entries(test).filter(([name]) => !hidden.includes(name));
  const refused = printer.lastEnd?.slot === slot ? printer.lastEnd.failure : null;
  const isEditable = (/** @type {unknown} */ value) => typeof value !== 'object' || (Array.isArray(value) && value.every((one) => typeof one === 'number'));
  const row = (/** @type {[string, unknown]} */ [name, proposed]) => {
    const isChanged = name in changed;
    const change = (/** @type {Event} */ event) => {
      const field = /** @type {HTMLInputElement} */ (event.target);
      const value = readValue(field.value, proposed);
      // What is not a value is not kept: the field shows again what the test will use
      if (value === undefined) field.value = formatValue(isChanged ? changed[name] : proposed);
      else actions.setValue(slot, name, formatValue(value) === formatValue(proposed) ? undefined : value);
    };
    return html`<div ?data-changed=${isChanged}>
      <dt><label for=${`value-${slot}-${name}`}>${label(name)}</label></dt>
      <dd>
        ${isEditable(proposed)
          ? html`<input id=${`value-${slot}-${name}`} name=${name} inputmode=${typeof proposed === 'string' ? 'text' : 'decimal'} .value=${formatValue(isChanged ? changed[name] : proposed)} @change=${change} />`
          : formatValue(proposed)}
        ${isChanged ? html`<small>${t('measure.proposed_value', { value: formatValue(proposed) })}</small>` : nothing}
        ${refused?.values.name === name ? html`<small class="refused" role="alert">${failureText(refused).what}</small>` : nothing}
      </dd>
    </div>`;
  };
  const count = Object.keys(changed).length;
  return html`
    <details class="values" ?open=${count > 0 || undefined}>
      <summary>${t('measure.values')}${count ? html`<mark>${t('measure.changed')}</mark>` : nothing}</summary>
      <dl>
        ${values.map(row)}
      </dl>
      ${count ? html`<button type="button" class="btn quiet" data-do="proposed-values" @click=${() => actions.resetValues(slot)}>${t('measure.proposed')}</button>` : nothing}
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
 * Why no test can start now, whatever the test
 * @param {State['printer']} printer
 */
function generalRefusal(printer) {
  if (!printer.canStart) return { what: t('measure.read_only'), todo: '' };
  if (printer.link !== 'ready') return { what: t(`link.${printer.link}.short`), todo: '' };
  if (printer.run) return { what: printer.run.slot ? t('measure.busy', { name: t(`slot.${printer.run.slot}.name`) }) : t('restore.running'), todo: '' };
  if (printer.versions) return { what: t('measure.versions'), todo: '' };
  if (printer.needsRestore) return { what: t('measure.restore_first'), todo: '' };
  return printer.blocked ? failureText(printer.blocked) : null;
}

/**
 * The button that starts the test of a slot, or why this printer cannot run it
 * @param {State} state
 * @param {Actions} actions
 * @param {Slot} slot
 */
function startOf(state, actions, slot) {
  const { printer } = state;
  const proposal = printer.proposals[slot];
  const refusal = proposal?.unavailable
    ? failureText({ code: proposal.unavailable, values: proposal.values ?? {} })
    : !proposal?.test
      ? { what: t('measure.no_proposal'), todo: '' }
      : null;
  if (refusal) return html`<p class="refusal" data-refusal><b>${refusal.what}</b> ${refusal.todo}</p>`;
  const values = { name: t(`slot.${slot}.name`), time: duration(proposal?.seconds ?? 0) };
  const start = (/** @type {SubmitEvent} */ event) => {
    event.preventDefault();
    const chosen = new FormData(/** @type {HTMLFormElement} */ (event.target));
    const frequency = Number(chosen.get('frequency'));
    actions.start(slot, chosen.has('frequency') ? { axis: chosen.get('axis'), frequency } : undefined);
  };
  // The time is the one of the proposed values. The program says the one of the changed values when it starts
  const isChanged = Object.keys(state.changes[slot] ?? {}).length > 0;
  const sentence = printer.results[slot] ? (isChanged ? 'measure.again_changed' : 'measure.again') : isChanged ? 'measure.start_changed' : 'measure.start';
  return html`
    <form @submit=${start}>
      ${slot === 'hold' && proposal?.test ? heldChoices(proposal.test, printer.results) : nothing}
      <button class="go wide" data-do="start" data-slot=${slot}>${t(sentence, values)}</button>
    </form>
    ${proposal ? testValues(state, actions, slot, proposal) : nothing}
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
 * One measurement inside a goal or a tool: what it found and what to do, then its test
 * @param {State} state
 * @param {Actions} actions
 * @param {Slot} slot
 * @param {boolean} isNamed for a goal with several measurements
 */
function measurement(state, actions, slot, isNamed) {
  const { printer, docs } = state;
  const measured = printer.results[slot];
  const definition = MEASUREMENTS[slot];
  const run = printer.run?.slot === slot ? printer.run : null;
  const advice = measured && definition.advice(measured.result, definition.prepareAdvice ? actions.prepared(measured.result, definition.prepareAdvice) : null);
  return html`
    <div class="measurement" data-slot=${slot}>
      ${isNamed ? html`<h3>${t(`slot.${slot}.name`)}</h3>` : nothing}
      ${measured
        ? html`${openItemsOf(slot, printer.results).map((item) => html`<p class="found">${signIcon(item.sign)}<span>${itemSentence(item, docs)}</span></p>`)}
            <p class="advice">${advice?.words}</p>
            ${advice?.lines ? copyLine(advice.lines) : nothing}`
        : nothing}
      ${run ? running(run) : generalRefusal(printer) ? nothing : startOf(state, actions, slot)}
    </div>
  `;
}

/**
 * @param {State} state
 * @param {Actions} actions
 */
function goals(state, actions) {
  const { printer, view } = state;
  const refusal = generalRefusal(printer);
  const goal = (/** @type {import('../review/goals.js').Goal} */ id) => {
    const isOpen = view.goal === id;
    const sign = goalSign(id, printer.results);
    // The last goal starts no test of its own: it plays with what the other ones measured
    const slots = id === 'unicorns' ? [] : GOALS[id];
    return html`
      <li class="goal" ?data-open=${isOpen}>
        <button data-goal=${id} aria-expanded=${isOpen} @click=${() => actions.openGoal(id)}>
          <span><b>${t(`goal.${id}.name`)}</b><small>${isOpen ? t(`goal.${id}.gives`) : t(`sign.${sign}`)}</small></span>
          ${signIcon(sign)}
        </button>
        ${isOpen
          ? html`<div class="inside">
              ${refusal && slots.length && !slots.some((slot) => slot === printer.run?.slot) ? html`<p class="refusal" data-refusal><b>${refusal.what}</b> ${refusal.todo}</p>` : nothing}
              ${slots.length ? slots.map((slot) => measurement(state, actions, slot, slots.length > 1)) : html`<p class="advice">${t('goal.unicorns.needs')}</p>`}
              ${slots.length && !refusal ? html`<p class="soft">${t('measure.warning')}</p>` : nothing}
            </div>`
          : nothing}
      </li>
    `;
  };
  return html`<ul class="goals">${GOAL_ORDER.map(goal)}</ul>`;
}

/**
 * A tool that serves no goal, as the held frequency: it is there while its stop is in the centre
 * @param {State} state
 * @param {Actions} actions
 */
function tool(state, actions) {
  const { printer, view } = state;
  const refusal = generalRefusal(printer);
  return html`
    <section class="card measure" aria-labelledby="measure-title">
      <h2 id="measure-title">${t(`slot.${view.stop}.name`)}</h2>
      <p class="purpose">${t(`slot.${view.stop}.purpose`)}</p>
      ${refusal ? html`<p class="refusal" data-refusal><b>${refusal.what}</b> ${refusal.todo}</p>` : nothing}
      ${measurement(state, actions, view.stop, false)}
    </section>
  `;
}

/**
 * @param {State} state
 * @param {Actions} actions
 */
export function left(state, actions) {
  return html`<aside id="left" aria-label=${t('left.label')}>
    ${verdict(state, actions)}${goals(state, actions)}${state.view.part || goalOf(state.view.stop) ? nothing : tool(state, actions)}
  </aside>`;
}
