// The sheet: the centre and the stop that it shows, drawn as one shape. It slides along the stops like a carriage.

const RADIUS = 16;
const SLIDE_MS = 320;
const easeOut = (/** @type {number} */ part) => 1 - (1 - part) ** 3;

/**
 * A box as [near, start, far, end]: "near" and "far" go from the centre to the stops, "start" and "end" go along them
 * @typedef {[number, number, number, number]} Box
 */

/**
 * @param {DOMRect} rect
 * @param {boolean} below the stops are under the centre, not at its right
 * @returns {Box}
 */
const boxOf = (rect, below) => (below ? [rect.top, rect.left, rect.bottom, rect.right] : [rect.left, rect.top, rect.right, rect.bottom]);

/**
 * The outline of the sheet, with its tab when a stop is attached
 * @param {Box} sheet
 * @param {Box | null} tab
 * @param {boolean} below
 */
export function outline(sheet, tab, below) {
  const point = (/** @type {number} */ across, /** @type {number} */ along) => {
    const [x, y] = below ? [along, across] : [across, along];
    return `${x.toFixed(1)} ${y.toFixed(1)}`;
  };
  const [near, start, far, end] = sheet;
  const back = `L${point(near + RADIUS, end)}Q${point(near, end)} ${point(near, end - RADIUS)}L${point(near, start + RADIUS)}Q${point(near, start)} ${point(near + RADIUS, start)}Z`;
  if (!tab) {
    return `M${point(near + RADIUS, start)}L${point(far - RADIUS, start)}Q${point(far, start)} ${point(far, start + RADIUS)}L${point(far, end - RADIUS)}Q${point(far, end)} ${point(far - RADIUS, end)}${back}`;
  }
  const [, tabStart, tabFar, tabEnd] = tab;
  const top = Math.max(start, tabStart);
  const low = Math.min(end, tabEnd);
  // A tab at an end of the sheet continues its side: the corner between them gets flat
  const before = Math.min(RADIUS, Math.max(0, (tabStart - start) / 2));
  const after = Math.min(RADIUS, Math.max(0, (end - tabEnd) / 2));
  return (
    `M${point(near + RADIUS, start)}L${point(far - before, start)}Q${point(far, start)} ${point(far, start + before)}` +
    `L${point(far, top - before)}Q${point(far, top)} ${point(far + before, top)}` +
    `L${point(tabFar - RADIUS, top)}Q${point(tabFar, top)} ${point(tabFar, top + RADIUS)}` +
    `L${point(tabFar, low - RADIUS)}Q${point(tabFar, low)} ${point(tabFar - RADIUS, low)}` +
    `L${point(far + after, low)}Q${point(far, low)} ${point(far, low + after)}` +
    `L${point(far, end - after)}Q${point(far, end)} ${point(far - after, end)}${back}`
  );
}

/**
 * @param {Document} page
 * @param {() => boolean} isCalm true when the user asked for less motion
 */
export function createFrame(page, isCalm) {
  /** @type {{sheet: Box, tab: Box | null, below: boolean} | null} */
  let shape = null;
  let frame = 0;

  function paint() {
    const holder = page.querySelector('#page');
    const sheet = /** @type {SVGElement | null} */ (page.querySelector('#sheet'));
    if (!shape || !holder || !sheet) return;
    // Only a narrow page scrolls: there the sheet is as high as what the page holds, without its own height
    sheet.style.height = '';
    if (shape.below) sheet.style.height = `${holder.scrollHeight}px`;
    sheet.querySelector('path')?.setAttribute('d', outline(shape.sheet, shape.tab, shape.below));
  }

  function measure() {
    const holder = page.querySelector('#page');
    const stage = page.querySelector('#stage');
    const stop = page.querySelector('#rail [aria-current="true"]');
    const rail = page.querySelector('#rail');
    if (!holder || !stage || !rail) return null;
    // Places inside the page, which scrolls on a narrow screen
    const origin = holder.getBoundingClientRect();
    const placeOf = (/** @type {Element} */ element) => {
      const rect = element.getBoundingClientRect();
      return new DOMRect(rect.x - origin.x + holder.scrollLeft, rect.y - origin.y + holder.scrollTop, rect.width, rect.height);
    };
    const below = rail.getBoundingClientRect().top >= stage.getBoundingClientRect().bottom - 1;
    // A stop that is not on the screen, as beside an open page of the documentation, has no tab
    const tab = stop?.getClientRects().length ? boxOf(placeOf(stop), below) : null;
    return { sheet: boxOf(placeOf(stage), below), tab, below };
  }

  return {
    /**
     * Put the sheet where the centre and its stop are now
     * @param {boolean} slide move there, when only the stop changed
     */
    place(slide) {
      const from = shape;
      const to = measure();
      cancelAnimationFrame(frame);
      if (!to) return;
      shape = to;
      const fromTab = from?.tab;
      const toTab = to.tab;
      if (!slide || isCalm() || !fromTab || !toTab || from.below !== to.below) return paint();
      const began = performance.now();
      const step = (/** @type {number} */ now) => {
        const part = easeOut(Math.min(1, (now - began) / SLIDE_MS));
        const tab = /** @type {Box} */ (fromTab.map((value, index) => value + (toTab[index] - value) * part));
        shape = { ...to, tab };
        paint();
        if (part < 1) frame = requestAnimationFrame(step);
      };
      frame = requestAnimationFrame(step);
    },
  };
}
