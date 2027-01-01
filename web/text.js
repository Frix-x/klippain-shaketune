// Every sentence of the page comes from here: t(key, values) reads locales/<language>.json. Numbers and units too.

const LANGUAGE = 'en';

/** @typedef {string | {[form: string]: string}} Sentence a text, or one text for each plural form of `count` */
/** @typedef {{[name: string]: string | number | null | undefined}} Values */

/** @type {{[key: string]: Sentence}} */
let sentences = {};
const plural = new Intl.PluralRules(LANGUAGE);

/** @param {{[key: string]: Sentence}} catalog the content of a file of locales/ */
export function setSentences(catalog) {
  sentences = catalog;
}

/** Address of the sentences, relative to the page */
export const SENTENCES_FILE = `locales/${LANGUAGE}.json`;

/** @param {string} key */
export function hasText(key) {
  return key in sentences;
}

/**
 * The sentence of a key, with its `{name}` places filled. A missing key gives the key, which a check refuses.
 * @param {string} key
 * @param {Values} [values]
 */
export function t(key, values = {}) {
  const sentence = sentences[key];
  if (sentence === undefined) return key;
  const text = typeof sentence === 'string' ? sentence : (sentence[plural.select(Number(values.count))] ?? sentence.other);
  return fill(text, values);
}

/**
 * Fill the places of a sentence. `{name}` takes the value as it is, `{name:.1}` a number with one decimal, and
 * `{name:.0%}` a part of one as a percentage: the `summary:` lines of docs/issues/ are written this way.
 * @param {string} text
 * @param {Values} values
 */
export function fill(text, values) {
  return text.replace(/\{(\w+)(?::\.(\d)(%?))?\}/g, (place, name, digits, percent) => {
    const value = values[name];
    if (value === undefined || value === null) return place;
    if (digits === undefined || typeof value !== 'number') return String(value);
    return percent ? `${number(value * 100, Number(digits))}%` : number(value, Number(digits));
  });
}

/**
 * @param {number} value
 * @param {number} [digits] number of decimals
 */
export function number(value, digits = 0) {
  return new Intl.NumberFormat(LANGUAGE, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value);
}

/**
 * A number with the digits that matter: 0.0823, 35.4, 6 140
 * @param {number} value
 * @param {number} [digits]
 */
export function significant(value, digits = 3) {
  return new Intl.NumberFormat(LANGUAGE, { maximumSignificantDigits: digits }).format(value);
}

/** @param {number} seconds a duration that a user waits for: "40 s", "2 min" */
export function duration(seconds) {
  if (seconds < 90) return t('unit.seconds', { value: Math.max(5, Math.round(seconds / 5) * 5) });
  return t('unit.minutes', { value: Math.round(seconds / 60) });
}

/** @param {number} seconds time left on a clock: "1:05" */
export function clock(seconds) {
  const whole = Math.max(0, Math.round(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

/**
 * @param {string} date a date of the program, "20270101_205809", which is in UTC
 * @returns {string} the day and the time at the place of the user
 */
export function dateTime(date) {
  const parts = /^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$/.exec(date);
  if (!parts) return date;
  const [year, month, day, hour, minute, second] = parts.slice(1).map(Number);
  const format = new Intl.DateTimeFormat(LANGUAGE, { dateStyle: 'medium', timeStyle: 'short' });
  return format.format(new Date(Date.UTC(year, month - 1, day, hour, minute, second)));
}
