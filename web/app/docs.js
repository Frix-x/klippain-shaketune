// The pages of docs/ that the page shows: one for each test, and one for each finding. Their first lines, between two
// "---", give the title and the sentence; the rest is the explanation.

/** @typedef {{title: string, summary: string, body: string}} Doc */

const TESTS = ['axes_map', 'belts', 'input_shaper', 'static_frequency', 'vibrations_profile'];

/**
 * @param {string} id the kind of a test, or the identifier of a finding
 * @returns {string} address of its page, relative to the page
 */
export function docAddress(id) {
  return `docs/${TESTS.includes(id) ? 'tests' : 'issues'}/${encodeURIComponent(id)}.md`;
}

/**
 * @param {string} markdown
 * @returns {Doc}
 */
export function parseDoc(markdown) {
  const parts = /^---\n([\s\S]*?)\n---\n?([\s\S]*)$/.exec(markdown);
  const [head, body] = parts ? [parts[1], parts[2]] : ['', markdown];
  /** @param {string} name */
  const line = (name) => new RegExp(`^${name}:\\s*(.*)$`, 'm').exec(head)?.[1].trim() ?? '';
  return { title: line('title'), summary: line('summary'), body };
}
