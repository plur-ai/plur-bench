/**
 * Tests for the full-context / no-memory control baselines (#11).
 * Run with: npm test
 *
 * Covers: mode classification, Recall@K becoming null (not 0%) for controls,
 * the no-memory floor under the mock judge, and the methodology schema accepting
 * control modes + a distinct fingerprint per mode. No network, no API key.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { isControlMode, toCategoryStat, type Stats } from './per-question.ts'
import { buildMethodology, methodologyHash, validateManifest, type MethodologyInput } from './methodology.ts'
import { judgeQuestion } from './judge-scoring.ts'
import { makeMockJudge, makeMockAnswerGenerator } from '../src/plur-core/judges/mock.ts'

const stats: Stats = { n: 10, hit1: 5, hit5: 8, hit10: 9, total_latency_ms: 120 }

test('isControlMode classifies the control baselines', () => {
  assert.equal(isControlMode('full-context'), true)
  assert.equal(isControlMode('no-memory'), true)
  assert.equal(isControlMode('bm25'), false)
  assert.equal(isControlMode('hybrid'), false)
})

test('toCategoryStat returns R@K rates for retrieval modes', () => {
  const s = toCategoryStat('multi-session', stats, true)
  assert.equal(s.r_at_1, 0.5)
  assert.equal(s.r_at_5, 0.8)
  assert.equal(s.avg_latency_ms, 12)
})

test('toCategoryStat returns null R@K for control modes (not 0%)', () => {
  const s = toCategoryStat('multi-session', stats, false)
  assert.equal(s.r_at_1, null)
  assert.equal(s.r_at_5, null)
  assert.equal(s.r_at_10, null)
  assert.equal(s.avg_latency_ms, 12) // latency is still measured
})

test('no-memory floor: empty context with the mock judge is incorrect', async () => {
  const r = await judgeQuestion({
    question: 'What is the capital of France?',
    gold: 'Paris',
    contextUnits: [], // no-memory: the model sees only the question
    answerGen: makeMockAnswerGenerator(),
    judge: makeMockJudge(),
  })
  assert.equal(r.correct, false)
})

const controlInput: MethodologyInput = {
  dataset: { name: 'longmemeval_s', sha256: null, source: 'hf:x', n_questions: 500 },
  protocol: { style: 'per-question', granularity: 'turn', top_k: 10, session_dedup: false },
  system: { name: 'control:full-context', mode: 'full-context', embedder: null, reranker: null, vendored_core_ref: null, adapter_config: {} },
  scoring: { metric: 'llm_judge_accuracy', judge_model: 'gpt-4o', answer_model: 'gpt-4o-mini', judge_prompt_sha256: 'a'.repeat(64), runs: 3 },
  environment: { harness_git_sha: null, node: 'v22', os: 'x', hardware: null, lockfile_sha256: null },
}

test('methodology accepts control modes and they hash distinctly', () => {
  const full = buildMethodology(controlInput)
  assert.equal(full.system.mode, 'full-context')
  const none = buildMethodology({ ...controlInput, system: { ...controlInput.system, name: 'control:no-memory', mode: 'no-memory' } })
  assert.notEqual(methodologyHash(full), methodologyHash(none))
})

test('manifest accepts null R@K for a control run', () => {
  const m = buildMethodology(controlInput)
  const manifest = validateManifest({
    run_id: 'full-context-turn-20260616-120000',
    generated_at: '2026-06-16T12:00:00.000Z',
    methodology: m,
    methodology_hash: methodologyHash(m),
    stats: {
      overall: { category: 'OVERALL', n: 500, r_at_1: null, r_at_5: null, r_at_10: null, avg_latency_ms: 0 },
      per_category: [],
    },
    accuracy: { mean: 0.72, sd: 0.01, runs: 3, per_run: [0.71, 0.72, 0.73] },
    cost: { tokens_in: 5_700_000, tokens_out: 12_000 },
  })
  assert.equal(manifest.stats.overall.r_at_5, null)
  assert.equal(manifest.methodology.system.name, 'control:full-context')
})
