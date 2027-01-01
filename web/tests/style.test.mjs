// The colours of the page: every pair of text and background that a state of a control uses can be read (WCAG AA).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { WEB } from './helpers.mjs';

const tokens = Object.fromEntries([...fs.readFileSync(path.join(WEB, 'style/tokens.css'), 'utf8').matchAll(/--([\w-]+):\s*(#[0-9a-f]{6})/g)].map((found) => [found[1], found[2]]));

function luminance(colour) {
  const parts = [1, 3, 5].map((at) => parseInt(colour.slice(at, at + 2), 16) / 255);
  const [red, green, blue] = parts.map((part) => (part <= 0.03928 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4));
  return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
}

function contrast(first, second) {
  const [light, dark] = [luminance(tokens[first]), luminance(tokens[second])].sort((one, other) => other - one);
  return (light + 0.05) / (dark + 0.05);
}

test('every text can be read on the backgrounds that it is written on', () => {
  const pairs = [
    // Text of the page, on each surface
    ['cream', 'ground'], ['cream', 'sheet'], ['cream', 'well'], ['cream', 'raised'],
    ['muted', 'ground'], ['muted', 'sheet'], ['muted', 'well'], ['muted', 'raised'],
    ['faint', 'ground'], ['faint', 'sheet'], ['faint', 'well'],
    // Buttons: at rest, under the mouse, pressed in, and the emergency stop under the mouse
    ['cream', 'control'], ['cream', 'hover'], ['ink', 'cream'], ['cream', 'stop'],
    // The signs
    ['yellow', 'ground'], ['yellow', 'sheet'], ['yellow', 'raised'],
  ];
  const weak = pairs.filter(([text, background]) => contrast(text, background) < 4.5).map(([text, background]) => `${text} on ${background}: ${contrast(text, background).toFixed(2)}`);
  assert.deepEqual(weak, []);
});

test('a pressed button keeps its light background under the mouse', () => {
  const base = fs.readFileSync(path.join(WEB, 'style/base.css'), 'utf8');
  assert.match(base, /\.btn\.quiet\[aria-pressed='true'\]:hover:enabled \{\s*background: var\(--cream\);[^}]*color: var\(--ink\);/);
});
