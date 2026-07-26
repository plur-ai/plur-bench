/**
 * Behaviour-preservation proof for the retrieval strategy refactor.
 * Run with: npm test
 *
 * `benchmark/per-question.ts` used to inline core's retrieval in its scoring
 * loop. Moving that block behind `RetrievalStrategy` is only safe if the
 * default strategy is BIT-FOR-BIT the same retrieval. `legacyRetrieve()` below
 * is a standalone verbatim copy of the pre-refactor block (git 744d133,
 * per-question.ts lines 614-641, plus the module-level `cosineSim`); every test
 * here asserts `VendoredCoreStrategy` produces the IDENTICAL ranked id list.
 *
 * Deterministic stand-ins for the embedder and reranker keep this keyless and
 * offline: real bge-small/bge-reranker weights are a ~500 MB download and would
 * make the equivalence check depend on model behaviour rather than on the
 * refactor. The stand-ins deliberately rank DIFFERENTLY from BM25, so RRF
 * fusion and the rerank pass both actually change the order — an equivalence
 * test where every stage was a no-op would prove nothing.
 *
 * Also pins the methodology-hash contract: the default strategy must keep
 * reporting `system.name = 'plur'` with no extra adapter_config, because that
 * pair feeds `methodologyHash()` and a changed hash invalidates every published
 * number AND rejects every existing checkpoint directory on resume.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { searchEngrams, engramSearchText } from '../src/plur-core/fts.ts'
import { rrfMerge, applyReranker } from '../src/plur-core/hybrid-search.ts'
import type { Engram } from '../src/plur-core/schemas/engram.ts'
import type { EmbedderAdapter } from '../src/plur-core/embedders/types.ts'
import type { RerankerAdapter } from '../src/plur-core/rerankers/types.ts'
import { VendoredCoreStrategy } from './strategy-vendored-core.ts'
import {
  DEFAULT_STRATEGY,
  createStrategy,
  isStrategyName,
  strategyAdapterConfig,
  strategySystemName,
  strategyUsesLocalModels,
  type StrategyMode,
} from './retrieval-strategy.ts'
import { buildMethodology, methodologyHash } from './methodology.ts'
import { parseArgs } from './per-question.ts'

// --- the pre-refactor code path, copied verbatim -------------------------

/** Verbatim copy of per-question.ts's module-level cosineSim @744d133. */
function cosineSim(a: Float32Array, b: Float32Array): number {
  let dot = 0, na = 0, nb = 0
  const n = Math.min(a.length, b.length)
  for (let i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12)
}

/** Verbatim copy of the inline retrieval block from per-question.ts @744d133
 *  (`opts.mode` → `mode`, `opts.topK` → `topK`, `q.question` → `query`). */
async function legacyRetrieve(
  engrams: Engram[],
  query: string,
  topK: number,
  mode: StrategyMode,
  embedder: EmbedderAdapter,
  reranker: RerankerAdapter,
): Promise<Engram[]> {
  let results: Engram[] = []
  if (mode === 'bm25') {
    results = searchEngrams(engrams, query, topK)
  } else {
    const fetchN = mode === 'rerank' ? Math.max(topK, 50) : topK
    const bm25 = searchEngrams(engrams, query, Math.min(engrams.length, fetchN * 3))
    const adapter = embedder!
    const texts = engrams.map(engramSearchText)
    const [queryVec, engramVecs] = await Promise.all([
      adapter.embed(query),
      adapter.embedBatch(texts),
    ])
    const vecScores: Array<{ engram: Engram; score: number }> = []
    for (let i = 0; i < engrams.length; i++) {
      vecScores.push({ engram: engrams[i], score: cosineSim(queryVec, engramVecs[i]) })
    }
    vecScores.sort((a, b) => b.score - a.score)
    const vecTop = vecScores.slice(0, Math.min(engrams.length, fetchN * 2)).map(s => s.engram)
    const merged = rrfMerge([bm25, vecTop])
    if (mode === 'rerank') {
      const reranked = await applyReranker(merged, query, { reranker: reranker! })
      results = reranked.engrams.slice(0, topK)
    } else {
      results = merged.slice(0, topK)
    }
  }
  return results
}

// --- deterministic offline fixtures --------------------------------------

/** Stable 32-bit string hash — the seed for the fake models. */
function hash32(s: string): number {
  let h = 2166136261 >>> 0
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 16777619) >>> 0
  }
  return h >>> 0
}

/**
 * Bag-of-vocabulary embedder. Each dimension counts one vocabulary word, so
 * cosine similarity is a real (if crude) lexical-overlap signal that ranks
 * differently from BM25 — exactly what makes the RRF stage observable.
 */
const VOCAB = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta']
const fakeEmbedder: EmbedderAdapter = {
  name: 'fake-bag-of-vocab',
  dim: VOCAB.length,
  modelId: 'test://bag-of-vocab',
  async embed(text: string): Promise<Float32Array> {
    const tokens = text.toLowerCase().split(/\W+/).filter(Boolean)
    const v = new Float32Array(VOCAB.length)
    for (let i = 0; i < VOCAB.length; i++) v[i] = tokens.filter(t => t === VOCAB[i]).length
    // Non-zero floor so an out-of-vocabulary document still has a defined
    // (identical for both paths) cosine rather than a 0/0 NaN.
    v[hash32(text) % VOCAB.length] += 0.25
    return v
  },
  async embedBatch(texts: string[]): Promise<Float32Array[]> {
    return Promise.all(texts.map(t => this.embed(t)))
  },
}

/** Deterministic pseudo-random reranker: a stable permutation of whatever RRF
 *  handed it, so the rerank stage provably reorders. */
const fakeReranker: RerankerAdapter = {
  name: 'fake-permuting-reranker',
  modelId: 'test://permute',
  async score(query: string, document: string): Promise<number> {
    return (hash32(query + '|' + document) % 100000) / 100000
  },
  async scoreBatch(query: string, documents: string[]): Promise<number[]> {
    return Promise.all(documents.map(d => this.score(query, d)))
  },
}

/** Minimal Engram, matching the shape per-question.ts's makeEngram builds. */
function engram(id: string, statement: string): Engram {
  return {
    id,
    version: 1,
    status: 'active',
    consolidated: false,
    type: 'behavioral',
    scope: 'global',
    visibility: 'private',
    statement,
    source: `test:${id}`,
    derivation_count: 0,
    pack: null,
    abstract: null,
    derived_from: null,
    knowledge_type: { memory_class: 'semantic', cognitive_level: 'apply' },
    tags: [],
    activation: { retrieval_strength: 0.7, storage_strength: 1, frequency: 0, last_accessed: '2026-01-01' },
    associations: [],
    feedback_signals: { positive: 0, negative: 0, neutral: 0 },
  } as unknown as Engram
}

/** A corpus big enough to exercise the overfetch arithmetic: with topK=10 the
 *  rerank path fetches min(N, 150) for BM25 and min(N, 100) for vectors, so N
 *  must straddle those bounds for the min() clamps to matter. */
function corpus(n: number): Engram[] {
  return Array.from({ length: n }, (_, i) => {
    const words = [
      VOCAB[i % VOCAB.length],
      VOCAB[(i * 3 + 1) % VOCAB.length],
      `token${i % 17}`,
      `filler${i}`,
      i % 5 === 0 ? 'alpha gamma retrieval memory engram' : 'unrelated chatter about lunch',
    ]
    return engram(`pq-${i}`, words.join(' '))
  })
}

const ids = (es: Engram[]): string[] => es.map(e => e.id)

const MODES: StrategyMode[] = ['bm25', 'hybrid', 'rerank']

// --- equivalence ---------------------------------------------------------

for (const mode of MODES) {
  for (const n of [7, 40, 120]) {
    test(`VendoredCoreStrategy matches the pre-refactor inline path — mode=${mode} corpus=${n}`, async () => {
      const engrams = corpus(n)
      const query = 'alpha gamma engram retrieval token3'
      const topK = 10

      const expected = await legacyRetrieve(engrams, query, topK, mode, fakeEmbedder, fakeReranker)

      const strategy = new VendoredCoreStrategy({ embedder: fakeEmbedder, reranker: fakeReranker })
      await strategy.prepare(engrams)
      const actual = await strategy.search(query, topK, mode)
      await strategy.teardown()

      assert.deepEqual(ids(actual), ids(expected), `${mode}/${n}: ranked ids diverged`)
      assert.ok(actual.length > 0, `${mode}/${n}: expected a non-empty result to compare`)
      assert.ok(actual.length <= topK, `${mode}/${n}: returned more than topK`)
    })
  }
}

test('equivalence holds at topK above 50, where the rerank fetchN clamp flips', async () => {
  // rerank uses fetchN = max(topK, 50): at topK=10 the 50 wins, at topK=80 the
  // topK wins. Both branches must match the legacy arithmetic.
  const engrams = corpus(200)
  const query = 'beta delta token5 memory'
  for (const topK of [10, 50, 80]) {
    const expected = await legacyRetrieve(engrams, query, topK, 'rerank', fakeEmbedder, fakeReranker)
    const strategy = new VendoredCoreStrategy({ embedder: fakeEmbedder, reranker: fakeReranker })
    await strategy.prepare(engrams)
    const actual = await strategy.search(query, topK, 'rerank')
    await strategy.teardown()
    assert.deepEqual(ids(actual), ids(expected), `topK=${topK}: ranked ids diverged`)
  }
})

test('the fixtures actually exercise fusion and reranking (guards a vacuous proof)', async () => {
  const engrams = corpus(60)
  const query = 'alpha gamma engram retrieval token3'
  const strategy = new VendoredCoreStrategy({ embedder: fakeEmbedder, reranker: fakeReranker })
  await strategy.prepare(engrams)
  const bm25 = ids(await strategy.search(query, 10, 'bm25'))
  const hybrid = ids(await strategy.search(query, 10, 'hybrid'))
  const rerank = ids(await strategy.search(query, 10, 'rerank'))
  await strategy.teardown()
  assert.notDeepEqual(hybrid, bm25, 'vector fusion changed nothing — the equivalence test would be vacuous')
  assert.notDeepEqual(rerank, hybrid, 'the rerank stage changed nothing — the equivalence test would be vacuous')
})

// --- strategy plumbing ---------------------------------------------------

test('an instance is reusable across questions (prepare/teardown are idempotent)', async () => {
  const strategy = new VendoredCoreStrategy({ embedder: fakeEmbedder, reranker: fakeReranker })
  const a = corpus(20)
  const b = corpus(30).map((e, i) => engram(`other-${i}`, e.statement))
  await strategy.prepare(a)
  const first = ids(await strategy.search('alpha gamma', 5, 'bm25'))
  await strategy.teardown()
  await strategy.teardown() // repeated teardown must not throw
  await strategy.prepare(b)
  const second = ids(await strategy.search('alpha gamma', 5, 'bm25'))
  await strategy.teardown()
  assert.ok(first.every(id => id.startsWith('pq-')), 'first question leaked non-corpus ids')
  assert.ok(second.every(id => id.startsWith('other-')), 'second question saw the first question corpus')
})

test('vendored-core refuses vector modes without the models rather than silently degrading', async () => {
  const strategy = new VendoredCoreStrategy({})
  await strategy.prepare(corpus(10))
  await assert.rejects(() => strategy.search('alpha', 5, 'hybrid'), /needs an embedder/)
  const noReranker = new VendoredCoreStrategy({ embedder: fakeEmbedder })
  await noReranker.prepare(corpus(10))
  await assert.rejects(() => noReranker.search('alpha', 5, 'rerank'), /needs a reranker/)
})

test('createStrategy builds the default in-process strategy', async () => {
  const s = await createStrategy(DEFAULT_STRATEGY, { embedder: fakeEmbedder, reranker: fakeReranker })
  assert.equal(s.name, 'vendored-core')
  assert.equal(strategyUsesLocalModels('vendored-core'), true)
  assert.equal(strategyUsesLocalModels('enterprise-http'), false)
  assert.equal(isStrategyName('vendored-core'), true)
  assert.equal(isStrategyName('nope'), false)
})

// --- methodology-hash stability -----------------------------------------

test('the default strategy leaves system.name and adapter_config untouched', () => {
  assert.equal(DEFAULT_STRATEGY, 'vendored-core')
  assert.equal(strategySystemName(DEFAULT_STRATEGY), 'plur')
  assert.deepEqual(strategyAdapterConfig(DEFAULT_STRATEGY), {})
  // A non-default strategy MUST perturb the fingerprint — it is a different
  // system under test, and silently reusing 'plur' would let enterprise numbers
  // be mistaken for core numbers.
  assert.notEqual(strategySystemName('enterprise-http'), 'plur')
  assert.deepEqual(strategyAdapterConfig('enterprise-http'), { retrieval_strategy: 'enterprise-http' })
})

test('methodologyHash for a vendored-core run is unchanged by the refactor', () => {
  // Pinned against the hash this exact block produced on main @744d133.
  // `environment` is excluded from the fingerprint, so this is host-independent.
  const m = buildMethodology({
    dataset: { name: 'longmemeval-s', sha256: 'a'.repeat(64), source: 'test', n_questions: 500 },
    protocol: { style: 'per-question', granularity: 'turn', top_k: 10, session_dedup: false },
    system: {
      name: strategySystemName(DEFAULT_STRATEGY),
      mode: 'hybrid',
      embedder: 'bge-small',
      reranker: null,
      vendored_core_ref: null,
      adapter_config: { ...strategyAdapterConfig(DEFAULT_STRATEGY) },
    },
    scoring: { metric: 'canonical_doc_r@k', judge_model: null, answer_model: null, judge_prompt_sha256: null, runs: 1 },
    environment: { harness_git_sha: null, node: 'v22.0.0', os: 'test', hardware: null, lockfile_sha256: null },
  })
  assert.equal(methodologyHash(m), 'a01004af2307c5dc')
})

// --- CLI flag ------------------------------------------------------------

test('--strategy defaults to vendored-core and parses the known names', () => {
  assert.equal(parseArgs([]).strategy, 'vendored-core')
  assert.equal(parseArgs(['--mode', 'bm25']).strategy, 'vendored-core')
  assert.equal(parseArgs(['--strategy', 'vendored-core']).strategy, 'vendored-core')
  assert.equal(parseArgs(['--strategy', 'enterprise-http']).strategy, 'enterprise-http')
  // Unrelated flags keep working alongside it.
  const opts = parseArgs(['--mode', 'hybrid', '--strategy', 'enterprise-http', '--top-k', '25'])
  assert.equal(opts.mode, 'hybrid')
  assert.equal(opts.topK, 25)
  assert.equal(opts.strategy, 'enterprise-http')
})
