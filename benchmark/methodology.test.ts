/**
 * Tests for methodology metadata + manifests (issue #7).
 * Run with: npm test
 *
 * Covers schema validation, the manifest schema, and the methodology hash —
 * specifically that it is stable, sensitive to protocol changes, and INsensitive
 * to environment changes (so two machines on the same protocol agree). No
 * network, no API keys.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  METHODOLOGY_SCHEMA_VERSION,
  buildMethodology,
  validateMethodology,
  validateManifest,
  methodologyHash,
  collectEnvironment,
  type MethodologyInput,
} from './methodology.ts'

const baseInput: MethodologyInput = {
  dataset: { name: 'longmemeval_s', sha256: 'a'.repeat(64), source: 'hf:xiaowu0162/longmemeval', n_questions: 500 },
  protocol: { style: 'per-question', granularity: 'chunk', top_k: 5, session_dedup: true },
  system: { name: 'plur', mode: 'hybrid', embedder: 'bge-small-en-v1.5', reranker: null, vendored_core_ref: null, adapter_config: {} },
  scoring: { metric: 'canonical_doc_r@k', judge_model: null, judge_prompt_sha256: null, runs: 1 },
  environment: { harness_git_sha: 'deadbeef', node: 'v22.0.0', os: 'darwin 25.0', hardware: '10x Apple M1 (arm64)', lockfile_sha256: null },
}

test('buildMethodology produces a schema-valid block with the current version', () => {
  const m = buildMethodology(baseInput)
  assert.equal(m.schema_version, METHODOLOGY_SCHEMA_VERSION)
  assert.equal(m.protocol.granularity, 'chunk')
  assert.deepEqual(m.comparability, { target: null, caveats: [] }) // defaulted
})

test('validateMethodology rejects an unknown schema_version', () => {
  const m = buildMethodology(baseInput)
  assert.throws(() => validateMethodology({ ...m, schema_version: 999 }))
})

test('validateMethodology rejects a missing required block', () => {
  const m = buildMethodology(baseInput) as Record<string, unknown>
  const { protocol, ...withoutProtocol } = m
  void protocol
  assert.throws(() => validateMethodology(withoutProtocol))
})

test('validateMethodology rejects an out-of-enum granularity', () => {
  const m = buildMethodology(baseInput)
  assert.throws(() => validateMethodology({ ...m, protocol: { ...m.protocol, granularity: 'paragraph' } }))
})

test('methodologyHash is stable for identical input', () => {
  assert.equal(methodologyHash(buildMethodology(baseInput)), methodologyHash(buildMethodology(baseInput)))
})

test('methodologyHash changes when a protocol field changes', () => {
  const a = methodologyHash(buildMethodology(baseInput))
  const b = methodologyHash(buildMethodology({ ...baseInput, protocol: { ...baseInput.protocol, session_dedup: false } }))
  const c = methodologyHash(buildMethodology({ ...baseInput, protocol: { ...baseInput.protocol, granularity: 'turn' } }))
  const d = methodologyHash(buildMethodology({ ...baseInput, system: { ...baseInput.system, embedder: 'openai-3-large' } }))
  assert.notEqual(a, b)
  assert.notEqual(a, c)
  assert.notEqual(a, d)
})

test('methodologyHash does NOT change when only the environment changes', () => {
  const a = methodologyHash(buildMethodology(baseInput))
  const b = methodologyHash(buildMethodology({
    ...baseInput,
    environment: { harness_git_sha: 'cafe', node: 'v23.1.0', os: 'linux 6.0', hardware: '128x AMD EPYC (x64)', lockfile_sha256: 'b'.repeat(64) },
  }))
  assert.equal(a, b)
})

test('methodologyHash does NOT change with scoring.runs (a count, not a protocol choice)', () => {
  const a = methodologyHash(buildMethodology(baseInput))
  const b = methodologyHash(buildMethodology({ ...baseInput, scoring: { ...baseInput.scoring, runs: 3 } }))
  assert.equal(a, b)
})

test('validateManifest accepts a well-formed manifest', () => {
  const m = buildMethodology(baseInput)
  const manifest = {
    run_id: 'hybrid-chunk-20260616-120000',
    generated_at: '2026-06-16T12:00:00.000Z',
    methodology: m,
    methodology_hash: methodologyHash(m),
    stats: {
      overall: { category: 'OVERALL', n: 500, r_at_1: 0.892, r_at_5: 0.97, r_at_10: 0.988, avg_latency_ms: 2184 },
      per_category: [
        { category: 'multi-session', n: 133, r_at_1: 0.932, r_at_5: 0.977, r_at_10: 0.992, avg_latency_ms: 1805 },
      ],
    },
  }
  assert.equal(validateManifest(manifest).run_id, 'hybrid-chunk-20260616-120000')
})

test('validateManifest rejects a manifest missing stats', () => {
  const m = buildMethodology(baseInput)
  assert.throws(() => validateManifest({ run_id: 'x', generated_at: 'y', methodology: m, methodology_hash: 'h' }))
})

test('methodologyHash changes when the answer model changes (#10)', () => {
  const a = methodologyHash(buildMethodology(baseInput))
  const b = methodologyHash(buildMethodology({
    ...baseInput,
    scoring: { ...baseInput.scoring, answer_model: 'gpt-4o-mini' },
  }))
  assert.notEqual(a, b)
})

test('manifest accepts optional accuracy + cost (llm_judge); defaults null otherwise', () => {
  const m = buildMethodology({ ...baseInput, scoring: { ...baseInput.scoring, metric: 'llm_judge_accuracy', answer_model: 'gpt-4o-mini' } })
  const base = {
    run_id: 'bm25-chunk-20260616-120000',
    generated_at: '2026-06-16T12:00:00.000Z',
    methodology: m,
    methodology_hash: methodologyHash(m),
    stats: { overall: { category: 'OVERALL', n: 10, r_at_1: 0.5, r_at_5: 0.8, r_at_10: 0.9, avg_latency_ms: 12 }, per_category: [] },
  }
  assert.equal(validateManifest(base).accuracy, null) // omitted -> default null
  assert.equal(validateManifest(base).cost, null)
  const withJudge = validateManifest({
    ...base,
    accuracy: { mean: 0.9, sd: 0.05, runs: 3, per_run: [0.85, 0.9, 0.95] },
    cost: { tokens_in: 1200, tokens_out: 340 },
  })
  assert.equal(withJudge.accuracy?.runs, 3)
  assert.equal(withJudge.cost?.tokens_in, 1200)
})

test('collectEnvironment returns a schema-shaped block on this host', () => {
  const env = collectEnvironment()
  assert.equal(typeof env.node, 'string')
  assert.equal(typeof env.os, 'string')
  // git sha is either null or a 40-hex string; never undefined
  assert.ok(env.harness_git_sha === null || /^[0-9a-f]{7,40}$/.test(env.harness_git_sha))
})
