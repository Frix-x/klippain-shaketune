// A graph on the page: a canvas that draws a plate at the size that it has, and the hand on it. Moving reads the
// values, dragging or pinching zooms, and the keyboard does both.

import { CURSOR_STEP, HIGHEST_DENSITY, SMALLEST_DRAG, SMALLEST_ZOOM, ZOOM_STEP, readPalette } from '../graphs/drawing.js';

/** @typedef {import('../graphs/plate.js').Plate} Plate */

class Figure extends HTMLElement {
  /** @type {Plate | null} */
  #plate = null;
  /** @type {unknown} */
  #result = null;
  /** @type {Partial<import('../graphs/plate.js').PlateOptions>} */
  #options = {};
  /** @type {number | null} */
  #cursor = null;
  /** @type {number | null} */
  #kept = null;
  /** @type {import('../graphs/plate.js').Drawn | null} */
  drawn = null;
  #canvas = document.createElement('canvas');
  #waiting = 0;
  /** Where a drag started, in pixels */
  /** @type {number | null} */
  #dragFrom = null;
  /** @type {number | null} */
  #dragTo = null;
  /** The fingers on the graph, by their identifier */
  /** @type {Map<number, number>} */
  #touches = new Map();
  /** @type {{distance: number, range: [number, number]} | null} */
  #pinch = null;
  #observer = new ResizeObserver(() => this.#schedule());

  constructor() {
    super();
    // Once, whatever the number of times that the graph is put in the page
    this.addEventListener('pointerdown', this.#press);
    this.addEventListener('pointermove', this.#move);
    this.addEventListener('pointerup', this.#release);
    this.addEventListener('pointercancel', this.#release);
    this.addEventListener('pointerleave', this.#leave);
    this.addEventListener('dblclick', this.#showAll);
    this.addEventListener('wheel', this.#wheel, { passive: false });
    this.addEventListener('keydown', this.#key);
  }

  connectedCallback() {
    if (!this.#canvas.isConnected) this.append(this.#canvas);
    this.#observer.observe(this);
    document.fonts.addEventListener('loadingdone', this.#fontsCame);
  }

  disconnectedCallback() {
    this.#observer.disconnect();
    document.fonts.removeEventListener('loadingdone', this.#fontsCame);
    cancelAnimationFrame(this.#waiting);
    this.#waiting = 0;
  }

  get plate() {
    return this.#plate;
  }
  set plate(plate) {
    this.#plate = plate;
    this.#schedule();
  }
  set result(result) {
    this.#result = result;
    this.#schedule();
  }
  set options(options) {
    this.#options = options;
    this.#schedule();
  }
  get cursor() {
    return this.#cursor;
  }
  /** The reading line, which the graphs of the same axis share */
  set cursor(place) {
    if (place === this.#cursor) return;
    this.#cursor = place;
    this.#schedule();
  }

  /** The place that a click kept: the reading line stays there until it is null again */
  set kept(/** @type {number | null} */ place) {
    this.#kept = place;
    this.cursor = place;
  }

  /** A word that was drawn before its font was there is drawn again */
  #fontsCame = () => this.#schedule();

  #schedule() {
    this.#waiting ||= requestAnimationFrame(() => this.#draw());
  }

  #draw() {
    this.#waiting = 0;
    const [width, height] = [this.clientWidth, this.clientHeight];
    if (!this.#plate || !this.#result || width < 8 || height < 8) return;
    const density = Math.min(HIGHEST_DENSITY, devicePixelRatio || 1);
    const canvas = this.#canvas;
    if (canvas.width !== Math.round(width * density) || canvas.height !== Math.round(height * density)) {
      canvas.width = Math.round(width * density);
      canvas.height = Math.round(height * density);
    }
    const context = /** @type {CanvasRenderingContext2D} */ (canvas.getContext('2d'));
    context.setTransform(density, 0, 0, density, 0, 0);
    context.clearRect(0, 0, width, height);
    const options = { ...this.#options, palette: readPalette(getComputedStyle(this)), cursor: this.#cursor };
    this.drawn = this.#plate.draw(context, { x: 0, y: 0, width, height }, this.#result, options);
    if (this.#dragFrom !== null && this.#dragTo !== null) {
      context.fillStyle = options.palette.text;
      context.globalAlpha = 0.14;
      context.fillRect(Math.min(this.#dragFrom, this.#dragTo), 0, Math.abs(this.#dragTo - this.#dragFrom), height);
      context.globalAlpha = 1;
    }
  }

  /** The place that a pixel of the page reads: on the horizontal axis, or the one of the nearest point of a curve */
  #placeAt(/** @type {number} */ clientX, /** @type {number} */ clientY = 0) {
    const axis = this.drawn?.axis;
    const box = this.getBoundingClientRect();
    if (!axis) return this.drawn?.pick?.(clientX - box.left, clientY - box.top) ?? null;
    const pixel = clientX - box.left;
    const place = axis.min + ((pixel - axis.left) / (axis.right - axis.left)) * (axis.max - axis.min);
    return Math.min(axis.max, Math.max(axis.min, place));
  }

  #read(/** @type {number | null} */ place) {
    if (this.#kept === null) this.dispatchEvent(new CustomEvent('st-cursor', { detail: place, bubbles: true }));
  }

  /** Ask for another visible range. A range as wide as the axis is no zoom */
  #zoomTo(/** @type {[number, number] | null} */ range) {
    const axis = this.drawn?.axis;
    if (!axis) return;
    const [lowest, highest] = axis.full;
    let zoom = null;
    if (range) {
      const span = Math.min(highest - lowest, Math.max((highest - lowest) * SMALLEST_ZOOM, range[1] - range[0]));
      const from = Math.min(highest - span, Math.max(lowest, (range[0] + range[1] - span) / 2));
      zoom = span >= (highest - lowest) * (1 - 1e-9) ? null : [from, from + span];
    }
    this.dispatchEvent(new CustomEvent('st-zoom', { detail: zoom, bubbles: true }));
  }

  /** Make the visible range larger or smaller, around a place that stays where it is */
  #zoomBy(/** @type {number} */ factor, /** @type {number} */ around) {
    const axis = this.drawn?.axis;
    if (!axis) return;
    this.#zoomTo([around - (around - axis.min) * factor, around + (axis.max - around) * factor]);
  }

  #press = (/** @type {PointerEvent} */ event) => {
    if (!this.drawn?.axis && !this.drawn?.pick) return;
    this.setPointerCapture(event.pointerId);
    if (event.pointerType !== 'touch') {
      this.#dragFrom = event.clientX - this.getBoundingClientRect().left;
      return;
    }
    if (!this.drawn.axis) return this.#read(this.#placeAt(event.clientX, event.clientY));
    this.#touches.set(event.pointerId, event.clientX);
    const [first, second] = [...this.#touches.values()];
    this.#pinch = second === undefined ? null : { distance: Math.abs(first - second), range: [this.drawn.axis.min, this.drawn.axis.max] };
    if (!this.#pinch) this.#read(this.#placeAt(event.clientX));
  };

  #move = (/** @type {PointerEvent} */ event) => {
    if (event.pointerType === 'touch') {
      if (!this.#touches.has(event.pointerId)) return;
      this.#touches.set(event.pointerId, event.clientX);
      const [first, second] = [...this.#touches.values()];
      if (!this.#pinch) return this.#read(this.#placeAt(event.clientX, event.clientY));
      const [from, to] = this.#pinch.range;
      const factor = this.#pinch.distance / Math.max(SMALLEST_DRAG, Math.abs(first - second));
      const middle = (from + to) / 2;
      return this.#zoomTo([middle - ((to - from) / 2) * factor, middle + ((to - from) / 2) * factor]);
    }
    this.#read(this.#placeAt(event.clientX, event.clientY));
    if (this.#dragFrom !== null && this.drawn?.axis) {
      this.#dragTo = event.clientX - this.getBoundingClientRect().left;
      this.#schedule();
    }
  };

  #release = (/** @type {PointerEvent} */ event) => {
    this.#touches.delete(event.pointerId);
    this.#pinch = null;
    const [from, to] = [this.#dragFrom, this.#dragTo];
    this.#dragFrom = this.#dragTo = null;
    // A press without a drag keeps the reading line there, or lets it go
    if (from !== null && (to === null || Math.abs(to - from) < SMALLEST_DRAG)) {
      const detail = this.#kept === null ? this.#placeAt(event.clientX, event.clientY) : null;
      this.dispatchEvent(new CustomEvent('st-keep', { detail, bubbles: true }));
    }
    if (from === null || to === null) return;
    this.#schedule();
    const left = this.getBoundingClientRect().left;
    const [start, end] = [this.#placeAt(left + Math.min(from, to)), this.#placeAt(left + Math.max(from, to))];
    if (Math.abs(to - from) >= SMALLEST_DRAG && start !== null && end !== null) this.#zoomTo([start, end]);
  };

  #leave = (/** @type {PointerEvent} */ event) => {
    if (event.pointerType !== 'touch' && this.#dragFrom === null) this.#read(null);
  };

  #showAll = () => this.#zoomTo(null);

  #wheel = (/** @type {WheelEvent} */ event) => {
    const place = this.#placeAt(event.clientX);
    // Where the page scrolls, the wheel scrolls it: the zoom then needs Ctrl, as in a map
    const scroller = this.closest('#page');
    const pageScrolls = scroller !== null && scroller.scrollHeight > scroller.clientHeight + 1;
    if (place === null || (pageScrolls && !event.ctrlKey)) return;
    event.preventDefault();
    this.#zoomBy(event.deltaY > 0 ? 1 + ZOOM_STEP : 1 - ZOOM_STEP, place);
  };

  #key = (/** @type {KeyboardEvent} */ event) => {
    const axis = this.drawn?.axis;
    if (!axis) return;
    const place = this.#cursor ?? (axis.min + axis.max) / 2;
    const step = (axis.max - axis.min) * CURSOR_STEP * (event.shiftKey ? 10 : 1);
    const actions = {
      ArrowLeft: () => this.#read(Math.max(axis.min, place - step)),
      ArrowRight: () => this.#read(Math.min(axis.max, place + step)),
      '+': () => this.#zoomBy(1 - ZOOM_STEP, place),
      '=': () => this.#zoomBy(1 - ZOOM_STEP, place),
      '-': () => this.#zoomBy(1 + ZOOM_STEP, place),
      0: () => this.#zoomTo(null),
    };
    const action = actions[/** @type {keyof typeof actions} */ (event.key)];
    if (!action) return;
    event.preventDefault();
    action();
  };
}

customElements.define('st-figure', Figure);
