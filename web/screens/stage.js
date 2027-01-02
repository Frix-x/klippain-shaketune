// The centre: the measurement of the chosen stop. Its graph, the values beside it, and a second graph in a drawer.

import { html, nothing } from '../vendor/lit-html.js';
import { SCALES } from '../app/view.js';
import { live } from '../graphs/plates/live.js';
import { moves } from '../graphs/plates/moves.js';
import { MEASUREMENTS } from '../measurements/index.js';
import { excitedNow } from '../printer/run.js';
import { itemsOf } from '../review/signs.js';
import { dateTime, hasText, t } from '../text.js';
import './figure.js';
import { itemTitle } from './left.js';
import { part } from './part.js';
import { runStrip } from './running.js';
import { signIcon } from './signs.js';

/** @typedef {import('../app/store.js').State} State */
/** @typedef {import('../app/actions.js').Actions} Actions */
/** @typedef {import('../measurements/index.js').Measurement} Measurement */

/** The page of the documentation of each stop: the one of its test */
const DOC_OF = { sensor: 'axes_map', belts: 'belts', x: 'input_shaper', y: 'input_shaper', motors: 'vibrations_profile', hold: 'static_frequency' };

/** What is known of the test of a stop before the printer proposes it: enough to draw its moves */
const TEST_OF = {
  sensor: { kind: 'axes_map' },
  belts: { kind: 'belts' },
  x: { kind: 'input_shaper', axis: 'x' },
  y: { kind: 'input_shaper', axis: 'y' },
  motors: { kind: 'vibrations_profile' },
  hold: { kind: 'static_frequency', axis: 'x' },
};

/**
 * A choice among a few, all visible
 * @param {string} label
 * @param {readonly string[]} choices
 * @param {string} chosen
 * @param {(choice: any) => void} choose
 * @param {(choice: string) => string} name
 */
function segments(label, choices, chosen, choose, name) {
  return html`
    <div class="seg" role="group" aria-label=${label}>
      ${choices.map((choice) => html`<button data-choice=${choice} aria-pressed=${choice === chosen} @click=${() => choose(choice)}>${name(choice)}</button>`)}
    </div>
  `;
}

/**
 * @param {State} state
 * @param {Actions} actions
 */
function header({ printer, view, docs }, actions) {
  const measured = printer.results[view.stop];
  const items = measured ? itemsOf(view.stop, measured) : [];
  return html`
    <header>
      <h1 tabindex="-1">${t(`slot.${view.stop}.name`)}</h1>
      <button class="help" data-do="doc" aria-label=${t('stage.help')} aria-expanded=${view.doc !== null} @click=${() => actions.openDoc(DOC_OF[view.stop])}>?</button>
      ${items.map(
        (item) => html`
          <button class="flag ${item.sign}" data-flag=${item.id} ?disabled=${!item.finding} @click=${() => actions.openDoc(item.id)}>
            ${signIcon(item.sign)}${itemTitle(item, docs)}
          </button>
        `,
      )}
      <span class="gap"></span>
      ${measured?.date ? html`<small class="date">${dateTime(measured.date)}</small>` : nothing}
      ${measured ? nothing : html`<small class="date" data-state="not-measured">${t(printer.link === 'ready' ? 'stage.not_measured' : 'stage.loading')}</small>`}
      ${measured
        ? html`<button class="btn quiet" data-do="table" aria-pressed=${view.table} @click=${actions.toggleTable}>${t('stage.values')}</button>`
        : nothing}
    </header>
  `;
}

/** The graphs that read the same thing share their reading line */
function shareCursor(/** @type {CustomEvent} */ event) {
  const source = /** @type {any} */ (event.target);
  const stage = /** @type {HTMLElement} */ (event.currentTarget);
  for (const figure of /** @type {any[]} */ ([...stage.querySelectorAll('st-figure')])) {
    if (figure.plate?.axis === source.plate?.axis) figure.cursor = event.detail;
  }
}

/**
 * @param {Measurement} measurement
 * @param {any} result
 * @param {import('../printer/source.js').Test | undefined} proposed the test that the printer proposes today
 */
function tables(measurement, result, proposed) {
  // The recording says the values of its test, and not which ones were proposed then: today's ones are beside them
  const test = Object.entries(result.context?.test ?? {}).filter(([name]) => name !== 'kind');
  const words = (/** @type {unknown} */ value) => (value === undefined ? '' : typeof value === 'object' ? JSON.stringify(value) : String(value));
  const used = test.length
    ? {
        title: t('table.values_used'),
        columns: [t('table.value'), t('table.used'), t('table.proposed_now')],
        rows: test.map(([name, value]) => [hasText(`parameter.${name}`) ? t(`parameter.${name}`) : name, words(value), words(proposed?.[name])]),
      }
    : null;
  return html`
    <div class="table" tabindex="0">
      ${[...measurement.tables(result), ...(used ? [used] : [])].map(
        (table) => html`
          <table>
            <caption>${table.title}</caption>
            <thead><tr>${table.columns.map((column) => html`<th scope="col">${column}</th>`)}</tr></thead>
            <tbody>${table.rows.map((row) => html`<tr>${row.map((cell, index) => (index ? html`<td>${cell}</td>` : html`<th scope="row">${cell}</th>`))}</tr>`)}</tbody>
          </table>
        `,
      )}
    </div>
  `;
}

/**
 * @param {State} state
 * @param {Actions} actions
 * @param {Measurement} measurement
 * @param {any} result
 */
function graphs({ view, printer, kept }, actions, measurement, result) {
  const variant = measurement.variants.find((id) => id === view.variant) ?? measurement.variants[0] ?? null;
  const zoomOf = (/** @type {import('../graphs/plate.js').Plate} */ plate) => (plate.axis === measurement.main.axis ? view.zoom : null);
  const keptOn = (/** @type {import('../graphs/plate.js').Plate} */ plate) => (kept !== null && plate.axis === kept.axis ? kept.place : null);
  const { drawer } = measurement;
  return html`
    ${measurement.variants.length > 1 || measurement.hasScale
      ? html`<div class="controls">
          ${measurement.variants.length > 1 ? segments(t('stage.variant'), measurement.variants, variant ?? '', actions.setVariant, (id) => t(`variant.${id}`)) : nothing}
          <span class="gap"></span>
          ${measurement.hasScale ? segments(t('stage.scale'), SCALES, view.scale, actions.setScale, (id) => t(`scale.${id}`)) : nothing}
        </div>`
      : nothing}
    <div class="body">
      ${view.table
        ? tables(measurement, result, printer.proposals[view.stop]?.test)
        : html`<st-figure
            class="main"
            tabindex="0"
            role="img"
            aria-label=${t('stage.figure', { name: t(`slot.${view.stop}.name`) })}
            .plate=${measurement.main}
            .result=${result}
            .options=${{ scale: view.scale, variant, zoom: view.zoom }}
            .kept=${keptOn(measurement.main)}
          ></st-figure>`}
      <dl class="facts">
        ${measurement.facts(result).map((fact) => html`<div><dt>${fact.label}</dt><dd>${fact.value}</dd></div>`)}
      </dl>
    </div>
    ${drawer
      ? html`<section class="drawer" ?data-open=${view.drawer}>
          <button class="handle" data-do="drawer" aria-expanded=${view.drawer} @click=${actions.toggleDrawer}>
            <b>${t(drawer.title)}</b>
            <i class="chevron" aria-hidden="true"></i>
          </button>
          <div class="panel">
            ${view.drawer
              ? html`<p class="note">${t(drawer.note)}</p>
                  <st-figure
                  tabindex="0"
                  role="img"
                  aria-label=${t(drawer.title)}
                  .plate=${drawer.plate}
                  .result=${result}
                  .options=${{ zoom: zoomOf(drawer.plate), extra: drawer.prepare ? actions.prepared(result, drawer.prepare) : null }}
                  .kept=${keptOn(drawer.plate)}
                ></st-figure>`
              : nothing}
          </div>
        </section>`
      : nothing}
  `;
}

/**
 * @param {State} state
 * @param {Actions} actions
 */
export function stage(state, actions) {
  const keep = (/** @type {CustomEvent} */ event) => {
    const { axis } = /** @type {any} */ (event.target).plate;
    actions.keep(event.detail === null ? null : { axis, place: event.detail });
  };
  const { printer, view } = state;
  const measured = printer.results[view.stop];
  const measurement = MEASUREMENTS[view.stop];
  // The test of the centre that runs is shown above what was measured before, which stays to compare
  const run = printer.run?.slot === view.stop ? printer.run : null;
  if (view.part) return html`<main id="stage" data-stop="part">${part(state, actions)}</main>`;
  return html`
    <main id="stage" data-stop=${view.stop} @st-cursor=${shareCursor} @st-keep=${keep} @st-zoom=${(/** @type {CustomEvent} */ event) => actions.setZoom(event.detail)}>
      ${header(state, actions)}
      ${run ? runStrip(run) : nothing}
      ${run?.live
        ? html`<st-figure
            class="live"
            role="img"
            aria-label=${t('stage.live')}
            .plate=${live}
            .result=${run.live}
            .options=${{ extra: excitedNow(run) }}
          ></st-figure>`
        : measured
          ? graphs(state, actions, measurement, measured.result)
        : html`<st-figure
            class="moves"
            role="img"
            aria-label=${`${t(printer.link === 'ready' ? 'stage.not_measured' : 'stage.loading')}. ${t('graph.moves')}`}
            .plate=${moves}
            .result=${printer.proposals[view.stop]?.test ?? TEST_OF[view.stop]}
            .options=${{}}
          ></st-figure>`}
    </main>
  `;
}
