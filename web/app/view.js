// What the page shows, written in the address after the "#": back, reload and a copied link give the same page.

import { SLOTS } from '../printer/source.js';
import { goalOf, isGoal } from '../review/goals.js';

/** @typedef {import('../printer/source.js').Slot} Slot */

/** Vertical scales of a spectrum: as the amplitude, so that small peaks stay visible, as measured, or in decibels */
export const SCALES = /** @type {const} */ (['root', 'linear', 'db']);
/** @typedef {typeof SCALES[number]} Scale */

/**
 * @typedef {object} View
 * @property {boolean} part the simulated part is in the centre: what the page opens on
 * @property {Slot} stop the measurement in the centre when the part is not, and the last one that was
 * @property {string | null} goal the goal that is open at the left. An address that names none opens the one of its stop
 * @property {boolean} drawer the drawer under the graph is open
 * @property {string | null} doc the page of the documentation beside the graph: a test or a finding
 * @property {boolean} table the values in place of the graph
 * @property {Scale} scale
 * @property {string | null} variant what the main graph shows, when its test has several choices
 * @property {[number, number] | null} zoom visible part of the horizontal axis
 * @property {string | null} demo the printer of the demonstration, in place of the real one
 */

/** @type {View} */
export const DEFAULT_VIEW = {
  part: true,
  stop: SLOTS[0],
  goal: null,
  drawer: false,
  doc: null,
  table: false,
  scale: 'root',
  variant: null,
  zoom: null,
  demo: null,
};

/**
 * @template T
 * @param {readonly T[]} allowed
 * @param {unknown} value
 * @param {T} fallback
 */
const oneOf = (allowed, value, fallback) => allowed.find((item) => item === value) ?? fallback;

/** @param {string | null} text "20-80" */
function parseZoom(text) {
  const [from, to] = (text ?? '').split('-').map(Number);
  return Number.isFinite(from) && Number.isFinite(to) && from < to ? /** @type {[number, number]} */ ([from, to]) : null;
}

/**
 * @param {string} hash the part of the address after the "#". What it does not say, or says wrongly, is the default
 * @returns {View}
 */
export function parseView(hash) {
  const asked = new URLSearchParams(hash.replace(/^#/, ''));
  const stop = oneOf(SLOTS, asked.get('stop'), DEFAULT_VIEW.stop);
  const goal = asked.get('goal');
  // An address that names no stop shows the part, with no goal open
  const part = !asked.has('stop');
  return {
    part,
    stop,
    goal: goal === null ? (part ? null : goalOf(stop)) : isGoal(goal) ? goal : null,
    drawer: asked.has('drawer'),
    doc: asked.get('doc'),
    table: asked.has('table'),
    scale: oneOf(SCALES, asked.get('scale'), DEFAULT_VIEW.scale),
    variant: asked.get('variant'),
    zoom: parseZoom(asked.get('zoom')),
    demo: asked.get('demo'),
  };
}

/**
 * @param {View} view
 * @returns {string} the address of a view, which only says what is not the default
 */
export function formatView(view) {
  /** @type {[string, string][]} */
  const parts = [];
  if (view.demo) parts.push(['demo', view.demo]);
  if (!view.part) parts.push(['stop', view.stop]);
  if (view.goal !== (view.part ? null : goalOf(view.stop))) parts.push(['goal', view.goal ?? 'none']);
  if (view.variant) parts.push(['variant', view.variant]);
  if (view.scale !== DEFAULT_VIEW.scale) parts.push(['scale', view.scale]);
  if (view.zoom) parts.push(['zoom', view.zoom.map((value) => +value.toFixed(2)).join('-')]);
  if (view.table) parts.push(['table', '']);
  if (view.drawer) parts.push(['drawer', '']);
  if (view.doc) parts.push(['doc', view.doc]);
  return `#${parts.map(([name, value]) => (value ? `${name}=${encodeURIComponent(value)}` : name)).join('&')}`;
}
