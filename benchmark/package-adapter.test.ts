/**
 * Tests for the package-backed retrieval mode (--mode package).
 * Run with: npm test
 *
 * The package mode drives an installed @plur-ai/core through its public API
 * (saveEngrams + loadEngrams + recallHybridWithMeta) instead of the vendored copy of the
 * retrieval code, so a run measures exactly what a user installs. These tests
 * use a stand-in Plur class: no model download, no network.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { packageSearch, type PlurLike } from './package-adapter.js'

interface Learned { statement: string; source?: string }

/** A stand-in for @plur-ai/core's Plur: stores what it is taught, and answers
 *  recall with a ranking chosen by the test. */
function fakePlurClass(opts: {
  rank: (learned: Learned[], query: string) => Learned[]
  mode?: string
  degradedReason?: string
  reranked?: number
  localComplete?: boolean
  /** Simulate loadEngrams silently dropping this many entries. */
  dropOnLoad?: number
  seen: { paths: string[]; closed: number; recallOptions: Record<string, unknown>[] }
}) {
  // A stand-in disk: saveEngrams writes here, FakePlur reads the store file at open.
  const disk = new Map<string, Array<{ id: string; statement: string; source?: string; status: string; type: string; scope: string }>>()
  const store = {
    saveEngrams(file: string, engrams: any[]) { disk.set(file, engrams) },
    loadEngrams(file: string) { return (disk.get(file) ?? []).slice(opts.dropOnLoad ?? 0) },
  }
  return class FakePlur implements PlurLike {
    static store = store
    private learned: Learned[] = []
    constructor(o: { path?: string; autoDiscover?: boolean }) {
      assert.ok(o.path, 'a store path must be given')
      assert.equal(o.autoDiscover, false, 'store discovery must be off so no other store is read')
      opts.seen.paths.push(o.path)
      const saved = disk.get(`${o.path}/engrams.yaml`)
      assert.ok(saved, 'the haystack must be saved to <path>/engrams.yaml before the store is opened')
      for (const e of saved) {
        assert.match(e.id, /^ENG-[A-Za-z0-9-]+$/)
        assert.equal(e.status, 'active')
        this.learned.push({ statement: e.statement, source: e.source })
      }
    }
    async recallHybridWithMeta(query: string, options?: Record<string, unknown>) {
      opts.seen.recallOptions.push(options ?? {})
      const ranked = opts.rank(this.learned, query)
      return {
        engrams: ranked.map((l, i) => ({ id: `ENG-r${i}`, statement: l.statement, source: l.source })),
        mode: opts.mode ?? 'hybrid',
        degraded_reason: opts.degradedReason,
        reranked: opts.reranked ?? (options?.rerank ? ranked.length : 0),
        local_complete: opts.localComplete ?? true,
        remote: { state: 'not_dialed', hosts: [] },
      }
    }
    async close() { opts.seen.closed++ }
  }
}

const units = [
  { text: 'user: I adopted a cat named Miso', session: 1 },
  { text: 'user: my sister lives in Lisbon', session: 2 },
  { text: 'user: Miso likes the window seat', session: 3 },
]

test('packageSearch ranks sessions in the order the package recalled the units', async () => {
  const seen = { paths: [] as string[], closed: 0, recallOptions: [] as Record<string, unknown>[] }
  const Plur = fakePlurClass({
    // Recall the third unit first, then the first: sessions 3, 1.
    rank: l => [l[2], l[0]],
    seen,
  })
  const r = await packageSearch({ Plur, store: (Plur as any).store, units, query: 'what is my cat called', topK: 10, rerank: false, questionId: 'q1' })
  assert.deepEqual(r.rankedSessions, [3, 1])
  assert.equal(r.statements[0], 'user: Miso likes the window seat')
})

test('packageSearch uses a fresh store per call, closes it, and removes it', async () => {
  const seen = { paths: [] as string[], closed: 0, recallOptions: [] as Record<string, unknown>[] }
  const Plur = fakePlurClass({ rank: l => l, seen })
  await packageSearch({ Plur, store: (Plur as any).store, units, query: 'a', topK: 5, rerank: false, questionId: 'q1' })
  await packageSearch({ Plur, store: (Plur as any).store, units, query: 'b', topK: 5, rerank: false, questionId: 'q2' })
  assert.equal(seen.paths.length, 2)
  assert.notEqual(seen.paths[0], seen.paths[1])
  assert.equal(seen.closed, 2)
  for (const p of seen.paths) assert.equal(fs.existsSync(p), false, `store dir ${p} should be removed`)
})

test('packageSearch asks for topK results, turns the deadline off, and passes rerank through', async () => {
  const seen = { paths: [] as string[], closed: 0, recallOptions: [] as Record<string, unknown>[] }
  const Plur = fakePlurClass({ rank: l => l, seen })
  await packageSearch({ Plur, store: (Plur as any).store, units, query: 'a', topK: 7, rerank: true, questionId: 'q1' })
  const o = seen.recallOptions[0]
  assert.equal(o.limit, 7)
  assert.equal(o.rerank, true)
  assert.ok(typeof o.deadline_ms === 'number' && (o.deadline_ms as number) >= 3_600_000, 'deadline must be effectively off')
})

test('packageSearch refuses a degraded recall instead of scoring it', async () => {
  const seen = { paths: [] as string[], closed: 0, recallOptions: [] as Record<string, unknown>[] }
  const Plur = fakePlurClass({ rank: l => l, mode: 'hybrid-degraded', degradedReason: 'embedding_model_missing', seen })
  await assert.rejects(
    packageSearch({ Plur, store: (Plur as any).store, units, query: 'a', topK: 5, rerank: false, questionId: 'q1' }),
    /degraded.*embedding_model_missing/,
  )
  assert.equal(seen.closed, 1, 'the store is closed even when the recall is refused')
})

test('packageSearch refuses an incomplete local result', async () => {
  const seen = { paths: [] as string[], closed: 0, recallOptions: [] as Record<string, unknown>[] }
  const Plur = fakePlurClass({ rank: l => l, localComplete: false, seen })
  await assert.rejects(
    packageSearch({ Plur, store: (Plur as any).store, units, query: 'a', topK: 5, rerank: false, questionId: 'q1' }),
    /incomplete/,
  )
})

test('packageSearch rejects a recalled engram whose session it cannot identify', async () => {
  const seen = { paths: [] as string[], closed: 0, recallOptions: [] as Record<string, unknown>[] }
  const Plur = fakePlurClass({ rank: () => [{ statement: 'stranger', source: 'elsewhere' }], seen })
  await assert.rejects(
    packageSearch({ Plur, store: (Plur as any).store, units, query: 'a', topK: 5, rerank: false, questionId: 'q1' }),
    /cannot map/,
  )
})

test('packageSearch refuses a keyword-only recall', async () => {
  const seen = { paths: [] as string[], closed: 0, recallOptions: [] as Record<string, unknown>[] }
  const Plur = fakePlurClass({ rank: l => l, mode: 'bm25-only', seen })
  await assert.rejects(
    packageSearch({ Plur, store: (Plur as any).store, units, query: 'a', topK: 5, rerank: false, questionId: 'q1' }),
    /bm25-only/,
  )
})

test('packageSearch refuses a rerank run where nothing was reranked (silent fallback to fused order)', async () => {
  const seen = { paths: [] as string[], closed: 0, recallOptions: [] as Record<string, unknown>[] }
  const Plur = fakePlurClass({ rank: l => l, reranked: 0, seen })
  await assert.rejects(
    packageSearch({ Plur, store: (Plur as any).store, units, query: 'a', topK: 5, rerank: true, questionId: 'q1' }),
    /not reranked/,
  )
})

test('packageSearch refuses when the store did not keep every saved unit', async () => {
  const seen = { paths: [] as string[], closed: 0, recallOptions: [] as Record<string, unknown>[] }
  const Plur = fakePlurClass({ rank: l => l, dropOnLoad: 1, seen })
  await assert.rejects(
    packageSearch({ Plur, store: (Plur as any).store, units, query: 'a', topK: 5, rerank: false, questionId: 'q1' }),
    /kept 2 of 3/,
  )
})
