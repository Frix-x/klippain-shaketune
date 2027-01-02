// Everything that a press can do. The screens call these functions, and read the store again.

import { createFileSource } from '../printer/file.js';
import { docAddress, parseDoc } from './docs.js';
import { goalOf, isGoal, stopOf } from '../review/goals.js';
import { DEFAULT_VIEW, formatView, parseView } from './view.js';

/** @typedef {import('./store.js').Store} Store */
/** @typedef {import('./view.js').View} View */
/** @typedef {import('../printer/source.js').PrinterSource} PrinterSource */
/** @typedef {import('../printer/source.js').Slot} Slot */
/** @typedef {import('../compute/client.js').Core} Core */

/**
 * What the actions need from the browser and from the rest of the page
 * @typedef {object} Surroundings
 * @property {Store} store
 * @property {Core} core
 * @property {(demo: string | null) => PrinterSource} createSource the printer, or a printer of the demonstration
 * @property {(address: string) => Promise<string>} readText reads a file of the page
 * @property {Pick<History, 'pushState' | 'replaceState'>} history
 */

/** @param {Surroundings} surroundings */
export function createActions({ store, core, createSource, readText, history }) {
  /** @type {PrinterSource | null} */
  let source = null;
  /** @type {Set<string>} */
  const asked = new Set();
  /** What the core computed for a graph of a result, kept as long as the result is */
  /** @type {WeakMap<object, unknown>} */
  const computed = new WeakMap();

  /** @param {PrinterSource} next */
  function useSource(next) {
    source?.close();
    source = next;
    next.listen((printer) => {
      store.set({ printer });
      // A file has one result: the page goes to it
      const [only] = /** @type {Slot[]} */ (Object.keys(printer.results));
      if (printer.source === 'file' && only && (store.get().view.part || only !== store.get().view.stop)) show({ part: false, stop: only, goal: goalOf(only) }, 'replaceState');
      readDocs();
    });
    store.set({ printer: next.state(), closedEnd: null });
  }

  /** @param {string} id */
  async function readDoc(id) {
    if (asked.has(id)) return;
    asked.add(id);
    const doc = await readText(docAddress(id)).then(parseDoc, () => null);
    store.set({ docs: { ...store.get().docs, [id]: doc } });
  }

  /** The sentences of the findings come from their pages, and so does the page that is open */
  function readDocs() {
    const { printer, view } = store.get();
    const findings = Object.values(printer.results).flatMap((measured) => measured.result.findings ?? []);
    for (const id of new Set([...findings.map((finding) => finding.id), ...(view.doc ? [view.doc] : [])])) readDoc(id);
  }

  /**
   * @param {Partial<View>} changes
   * @param {'pushState' | 'replaceState'} how a new step of the history, or the same one
   */
  function show(changes, how) {
    const before = store.get();
    const view = { ...before.view, ...changes };
    history[how](null, '', formatView(view));
    store.set({ view, kept: view.part || view.stop !== before.view.stop ? null : before.kept });
    readDocs();
  }

  return {
    /** The address changed by itself: back, forward, or a link */
    readAddress(/** @type {string} */ hash) {
      const previous = store.get().view;
      const view = parseView(hash);
      store.set({ view, kept: null });
      if (!source || view.demo !== previous.demo) useSource(createSource(view.demo));
      readDocs();
    },
    /** The simulated part, in the centre */
    openPart: () => show({ part: true, doc: null, table: false, zoom: null }, 'pushState'),
    /** @param {Slot} stop */
    open: (stop) => show({ part: false, stop, goal: goalOf(stop) ?? store.get().view.goal, doc: null, table: false, variant: null, zoom: null }, 'pushState'),
    /**
     * Open a goal in place, with the measurement that it needs first in the centre. The open one is closed
     * @param {string} goal
     */
    openGoal(goal) {
      const { view, printer } = store.get();
      if (view.goal === goal || !isGoal(goal)) return show({ goal: null }, 'pushState');
      // The last goal plays on the part. The other ones show their measurement, and the centre stays when it has one
      if (goal === 'unicorns') return show({ goal, part: true, doc: null, table: false, zoom: null }, 'pushState');
      const stop = !view.part && goalOf(view.stop) === goal ? view.stop : stopOf(goal, printer.results);
      show({ goal, part: false, stop, ...(stop === view.stop ? {} : { doc: null, table: false, variant: null, zoom: null }) }, 'pushState');
    },
    /**
     * A finding, on its graph and with its page
     * @param {Slot} stop
     * @param {string} doc
     */
    openFinding: (stop, doc) => show({ part: false, stop, goal: goalOf(stop) ?? store.get().view.goal, doc, table: false, variant: null, zoom: null }, 'pushState'),
    toggleDrawer: () => show({ drawer: !store.get().view.drawer }, 'pushState'),
    /** @param {string | null} doc */
    openDoc: (doc) => show({ doc }, 'pushState'),
    toggleTable: () => show({ table: !store.get().view.table }, 'pushState'),
    /** @param {View['scale']} scale */
    setScale: (scale) => show({ scale }, 'replaceState'),
    /** @param {string | null} variant */
    setVariant: (variant) => show({ variant, zoom: null }, 'replaceState'),
    /** @param {View['zoom']} zoom */
    setZoom: (zoom) => show({ zoom }, 'replaceState'),
    /** @param {import('./store.js').State['kept']} kept */
    keep: (kept) => store.set({ kept }),
    /** @param {string | null} demo */
    chooseDemo(demo) {
      show({ ...DEFAULT_VIEW, demo }, 'pushState');
      useSource(createSource(demo));
    },
    /** @param {File} file a recording or a result, read and never sent anywhere */
    openFile: (file) => useSource(createFileSource(file, core)),
    closeFile: () => useSource(createSource(store.get().view.demo)),
    /**
     * @param {Slot} slot
     * @param {{[name: string]: unknown}} [changes] values of the test that the user chose
     */
    start: (slot, changes) => source?.start(slot, { ...store.get().changes[slot], ...changes }),
    /**
     * Change a value of a test, or go back to the proposed one
     * @param {Slot} slot
     * @param {string} name
     * @param {unknown} [value]
     */
    setValue(slot, name, value) {
      const { [name]: _before, ...others } = store.get().changes[slot] ?? {};
      store.set({ changes: { ...store.get().changes, [slot]: value === undefined ? others : { ...others, [name]: value } } });
    },
    /** @param {Slot} slot */
    resetValues: (slot) => store.set({ changes: { ...store.get().changes, [slot]: {} } }),
    stop: () => source?.stop(),
    restore: () => source?.restore(),
    emergencyStop: () => source?.emergencyStop(),
    /** @param {boolean} wanted the running test is in the centre of a page that is looked at */
    watch: (wanted) => source?.watch(wanted),
    closeEnd: () => store.set({ closedEnd: store.get().printer.lastEnd }),
    /**
     * What a graph needs from the core, or null while it is computed. The page is drawn again when it is there
     * @param {object} result
     * @param {(result: any, core: Core) => Promise<unknown>} prepare
     */
    prepared(result, prepare) {
      if (!computed.has(result)) {
        computed.set(result, null);
        prepare(result, core).then(
          (extra) => {
            computed.set(result, extra);
            store.set({});
          },
          () => {},
        );
      }
      return computed.get(result) ?? null;
    },
  };
}

/** @typedef {ReturnType<typeof createActions>} Actions */
