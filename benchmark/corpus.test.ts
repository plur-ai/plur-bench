/**
 * Tests for corpus integrity (issue #9).
 * Run with: npm test
 *
 * Covers the sha256 helper, the datasets.yaml loader/validation, the pin
 * predicate, and the verify state machine (match / mismatch / unpinned /
 * missing). No network, no API keys, no large corpus.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import * as fs from 'fs'
import * as os from 'os'
import * as path from 'path'
import {
  sha256OfFile,
  isValidSha256,
  isPinned,
  loadDatasets,
  verifyCorpus,
} from './corpus.ts'

// sha256 of exactly "plur-bench corpus integrity fixture\n", precomputed with
// `shasum -a 256` — pins the helper to the standard algorithm/encoding.
const FIXTURE_TEXT = 'plur-bench corpus integrity fixture\n'
const FIXTURE_SHA = '93af0e8c1ab67ca2c95ec1dac5cf284d253bcd41fa326058f127deaf4857bec6'

function tmpFile(contents: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pb-corpus-test-'))
  const p = path.join(dir, 'f')
  fs.writeFileSync(p, contents)
  return p
}

test('sha256OfFile matches the standard digest and is deterministic', () => {
  const p = tmpFile(FIXTURE_TEXT)
  assert.equal(sha256OfFile(p), FIXTURE_SHA)
  assert.equal(sha256OfFile(p), sha256OfFile(p))
})

test('sha256OfFile is byte-sensitive (one flipped char changes the digest)', () => {
  const a = sha256OfFile(tmpFile(FIXTURE_TEXT))
  const b = sha256OfFile(tmpFile(FIXTURE_TEXT.replace('fixture', 'Fixture')))
  assert.notEqual(a, b)
})

test('isValidSha256 accepts 64-char lowercase hex only', () => {
  assert.equal(isValidSha256(FIXTURE_SHA), true)
  assert.equal(isValidSha256(''), false)
  assert.equal(isValidSha256(null), false)
  assert.equal(isValidSha256('ABC'), false)
  assert.equal(isValidSha256(FIXTURE_SHA.toUpperCase()), false) // uppercase not accepted
  assert.equal(isValidSha256(FIXTURE_SHA + '00'), false) // too long
})

test('isPinned reflects whether a dataset carries a usable checksum', () => {
  assert.equal(isPinned({ sha256: FIXTURE_SHA }), true)
  assert.equal(isPinned({ sha256: '' }), false)
  assert.equal(isPinned({ sha256: null }), false)
})

test('loadDatasets parses and shallow-validates the registry', () => {
  const yamlText = `datasets:
  longmemeval-s:
    name: LongMemEval-S
    source: hf:xiaowu0162/longmemeval
    file: data/longmemeval_s.json
    local: corpus/longmemeval_s.json
    sha256: ""
    license: research use
    n_questions: 500
`
  const p = tmpFile(yamlText)
  const cfg = loadDatasets(p)
  assert.equal(cfg.datasets['longmemeval-s'].name, 'LongMemEval-S')
  assert.equal(cfg.datasets['longmemeval-s'].n_questions, 500)
})

test('loadDatasets rejects a registry missing required fields', () => {
  const bad = tmpFile(`datasets:
  broken:
    name: Broken
    source: x
`) // missing file + local
  assert.throws(() => loadDatasets(bad), /missing required field/)
})

test('loadDatasets rejects a file with no datasets map', () => {
  const bad = tmpFile('something_else: true\n')
  assert.throws(() => loadDatasets(bad), /missing a top-level 'datasets:'/)
})

test('verifyCorpus: match when checksum equals the pin', () => {
  const p = tmpFile(FIXTURE_TEXT)
  assert.deepEqual(verifyCorpus(p, FIXTURE_SHA), {
    status: 'match',
    actual: FIXTURE_SHA,
    expected: FIXTURE_SHA,
  })
})

test('verifyCorpus: mismatch when the file differs from the pin', () => {
  const p = tmpFile('totally different bytes\n')
  const res = verifyCorpus(p, FIXTURE_SHA)
  assert.equal(res.status, 'mismatch')
  assert.equal(res.expected, FIXTURE_SHA)
  assert.notEqual(res.actual, FIXTURE_SHA)
})

test('verifyCorpus: unpinned when no valid checksum is supplied', () => {
  const p = tmpFile(FIXTURE_TEXT)
  for (const expected of ['', null, undefined, 'not-a-hash']) {
    const res = verifyCorpus(p, expected as string | null | undefined)
    assert.equal(res.status, 'unpinned')
    assert.equal(res.actual, FIXTURE_SHA) // still reports the computed digest to record
    assert.equal(res.expected, null)
  }
})

test('verifyCorpus: missing when the file does not exist', () => {
  const res = verifyCorpus('/no/such/corpus.json', FIXTURE_SHA)
  assert.equal(res.status, 'missing')
  assert.equal(res.actual, null)
})

test('the shipped config/datasets.yaml is valid and contains longmemeval-s', () => {
  const cfg = loadDatasets() // default path = shipped config
  assert.ok(cfg.datasets['longmemeval-s'], 'longmemeval-s entry present')
  assert.equal(cfg.datasets['longmemeval-s'].local, 'corpus/longmemeval_s.json')
})
