/**
 * Tests for the published-numbers registry + report generator (#8).
 * Run with: npm test. No network.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import * as fs from 'fs'
import * as os from 'os'
import * as path from 'path'
import { loadPublished, metricFamily } from './published.ts'
import { compareRunToTarget, renderComparison, spliceSection, readManifests, MARK_START, MARK_END } from './report.ts'
import { buildMethodology, type MethodologyInput, type Manifest } from './methodology.ts'

function tmp(contents: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pb-report-test-'))
  const p = path.join(dir, 'reg.yaml')
  fs.writeFileSync(p, contents)
  return p
}

const REG = {
  published: [
    { id: 'gbrain-lme-r5', system: 'gbrain', dataset: 'longmemeval-s', metric: 'r_at_5' as const, unit: 'percent' as const, value: 97.6,
      protocol: { granularity: 'chunk' as const, top_k: 5, embedder: null, judge_model: null, notes: '' },
      source: 'https://x', date: '2026', verified: true, caveats: [] },
  ],
}

const baseInput: MethodologyInput = {
  dataset: { name: 'LongMemEval-S', sha256: null, source: 'hf:x', n_questions: 500 },
  protocol: { style: 'per-question', granularity: 'chunk', top_k: 5, session_dedup: false },
  system: { name: 'plur', mode: 'hybrid', embedder: 'bge-small', reranker: null, vendored_core_ref: null, adapter_config: {} },
  scoring: { metric: 'canonical_doc_r@k', judge_model: null, answer_model: null, judge_prompt_sha256: null, runs: 1 },
  environment: { harness_git_sha: null, node: 'v22', os: 'x', hardware: null, lockfile_sha256: null },
  comparability: { target: 'gbrain-lme-r5', caveats: [] },
}

test('loadPublished parses the shipped registry and every entry has a source', () => {
  const reg = loadPublished()
  assert.ok(reg.published.length >= 7)
  for (const e of reg.published) assert.ok(e.source.length > 0)
  assert.ok(reg.published.some(e => e.id === 'gbrain-lme-r5'))
})

test('loadPublished rejects duplicate ids', () => {
  const p = tmp('published:\n  - {id: a, system: s, dataset: d, metric: r_at_5, unit: percent, value: 1, protocol: {}, source: u, date: x, verified: true}\n  - {id: a, system: s2, dataset: d, metric: r_at_5, unit: percent, value: 2, protocol: {}, source: u, date: x, verified: true}\n')
  assert.throws(() => loadPublished(p), /duplicate id/)
})

test('metricFamily splits retrieval from accuracy', () => {
  assert.equal(metricFamily('r_at_5'), 'retrieval')
  assert.equal(metricFamily('r_at_10'), 'retrieval')
  assert.equal(metricFamily('accuracy'), 'accuracy')
  assert.equal(metricFamily('locomo_j'), 'accuracy')
})

test('compareRunToTarget: comparable when dataset+granularity+family match', () => {
  assert.deepEqual(compareRunToTarget(buildMethodology(baseInput), REG), { status: 'comparable' })
})

test('compareRunToTarget: protocol-differs names the mismatched field', () => {
  const turn = buildMethodology({ ...baseInput, protocol: { ...baseInput.protocol, granularity: 'turn' } })
  const c = compareRunToTarget(turn, REG)
  assert.equal(c.status, 'protocol-differs')
  assert.match((c as { reason: string }).reason, /granularity turn≠chunk/)
})

test('compareRunToTarget: accuracy run vs a retrieval target is a metric-family mismatch', () => {
  const judged = buildMethodology({ ...baseInput, scoring: { ...baseInput.scoring, metric: 'llm_judge_accuracy', judge_model: 'gpt-4o', answer_model: 'gpt-4o-mini' } })
  const c = compareRunToTarget(judged, REG)
  assert.equal(c.status, 'protocol-differs')
  assert.match((c as { reason: string }).reason, /metric family accuracy≠retrieval/)
})

test('compareRunToTarget: no-target and unknown-target', () => {
  const noTarget = buildMethodology({ ...baseInput, comparability: { target: null, caveats: [] } })
  assert.deepEqual(compareRunToTarget(noTarget, REG), { status: 'no-target' })
  const bad = buildMethodology({ ...baseInput, comparability: { target: 'does-not-exist', caveats: [] } })
  assert.equal(compareRunToTarget(bad, REG).status, 'unknown-target')
})

test('renderComparison splits families, marks unverified, and shows the no-runs note', () => {
  const reg = loadPublished()
  const out = renderComparison([], reg)
  assert.match(out, /### Retrieval — Recall@K/)
  assert.match(out, /### End-to-end accuracy/)
  assert.match(out, /⚠ unverified/) // mastra et al.
  assert.match(out, /No local run manifests found/)
})

test('renderComparison renders a run row with its comparability flag', () => {
  const manifest: Manifest = {
    run_id: 'hybrid-chunk-x', generated_at: 'x',
    methodology: buildMethodology(baseInput),
    methodology_hash: 'h',
    stats: { overall: { category: 'OVERALL', n: 500, r_at_1: 0.89, r_at_5: 0.976, r_at_10: 0.99, avg_latency_ms: 1 }, per_category: [] },
    accuracy: null, cost: null, locally_reproducible: true,
  }
  const out = renderComparison([manifest], REG)
  assert.match(out, /plur \(this harness\)/)
  assert.match(out, /97\.6%/)
  assert.match(out, /✓ comparable/)
})

test('spliceSection replaces between markers and throws when absent', () => {
  const readme = `A\n${MARK_START}\nOLD\n${MARK_END}\nB`
  const out = spliceSection(readme, 'NEW')
  assert.match(out, /A\n<!-- BENCH:COMPARISON START -->\nNEW\n<!-- BENCH:COMPARISON END -->\nB/)
  assert.doesNotMatch(out, /OLD/)
  assert.throws(() => spliceSection('no markers here', 'NEW'), /missing the/)
})

test('readManifests returns [] for a missing results dir', () => {
  assert.deepEqual(readManifests('/no/such/dir'), [])
})
