// The files that are not ours are the ones that vendor.json describes: same content, with a licence.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { WEB, readJson } from './helpers.mjs';

const FOLDER = path.join(WEB, 'vendor');
const described = readJson('vendor/vendor.json');

test('every vendored file is described, and has the content that was checked', () => {
  const ours = (name) => name === 'vendor.json' || name.endsWith('.d.ts') || name.endsWith('.LICENSE');
  assert.deepEqual(fs.readdirSync(FOLDER).filter((name) => !ours(name)).sort(), Object.keys(described).sort());
  for (const [name, { sha256, version, licence, licence_file: licenceFile }] of Object.entries(described)) {
    const digest = crypto.createHash('sha256').update(fs.readFileSync(path.join(FOLDER, name))).digest('hex');
    assert.equal(digest, sha256, `${name} is not the file that vendor.json describes`);
    assert.ok(version && licence, `${name} needs a version and a licence`);
    assert.ok(fs.statSync(path.join(FOLDER, licenceFile)).size > 500, `${name} needs its licence text`);
  }
});
