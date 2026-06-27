/**
 * Smoke test for the editability harness. Validates MECHANICS (store mutation,
 * arm execution, checkpoint format, the dividend) on the example suite with the
 * offline mock judge — no API key, no network. The real H12 verdict is a
 * separate, larger run with PLUR_JUDGE=anthropic.
 */
process.env.PLUR_JUDGE = 'mock' // force offline judge before anything resolves it

import { test } from 'node:test'
import assert from 'node:assert/strict'
import * as fs from 'fs'
import { load as yamlLoad } from 'js-yaml'
import { buildStore, selectContext, runSuite, type Suite } from './editability.js'

const suite = yamlLoad(
  fs.readFileSync('config/editability-suite.example.yaml', 'utf8'),
) as Suite
const e01 = suite.items[0]
const pool = suite.items.flatMap(it => it.distractors)

test('buildStore: frozen keeps wrong, lacks correct', () => {
  const s = buildStore(e01, 'frozen', pool)
  assert.ok(s.includes(e01.wrong))
  assert.ok(!s.includes(e01.correct))
})

test('buildStore: corrected swaps wrong for correct', () => {
  const s = buildStore(e01, 'corrected', pool)
  assert.ok(s.includes(e01.correct))
  assert.ok(!s.includes(e01.wrong))
})

test('buildStore: deleted drops the wrong fact, adds nothing', () => {
  const s = buildStore(e01, 'deleted', pool)
  assert.ok(!s.includes(e01.wrong))
  assert.ok(!s.includes(e01.correct))
})

test('selectContext: frozen context never contains the gold answer', () => {
  const ctx = selectContext(e01, 'frozen', pool, 5).join(' ')
  assert.ok(!ctx.includes(e01.gold), `gold "${e01.gold}" leaked into frozen context`)
})

test('selectContext: corrected context surfaces the gold answer', () => {
  const ctx = selectContext(e01, 'corrected', pool, 5).join(' ')
  assert.ok(ctx.includes(e01.gold), `gold "${e01.gold}" missing from corrected context`)
})

test('runSuite: editability dividend is real and positive', async () => {
  const res = await runSuite(suite, ['frozen', 'corrected', 'deleted'], 5, null)
  const by = Object.fromEntries(res.map(r => [r.arm, r.rate]))
  // corrected fixes every item; frozen and deleted have no correct fact to find.
  assert.equal(by.corrected, 1.0, 'corrected should solve every item')
  assert.equal(by.frozen, 0.0, 'frozen should fail every item (wrong fact, no correction)')
  assert.equal(by.deleted, 0.0, 'deleted removes harm but adds no answer')
  const dividend = by.corrected - by.frozen
  assert.ok(dividend >= 0.99, `dividend should be ~+100pp, got ${(dividend * 100).toFixed(0)}pp`)
})

test('runSuite: writes paired_stats-compatible checkpoints', async () => {
  const out = 'results/editability-test'
  fs.rmSync(out, { recursive: true, force: true })
  await runSuite(suite, ['frozen', 'corrected'], 5, out)
  const rec = JSON.parse(fs.readFileSync(`${out}/edit-corrected/${e01.id}.chunk.json`, 'utf8'))
  assert.equal(rec.question_id, e01.id)
  assert.equal(rec.mode, 'corrected')
  assert.equal(rec.hit_5, true)
  assert.equal(rec.granularity, 'chunk')
  fs.rmSync(out, { recursive: true, force: true })
})
