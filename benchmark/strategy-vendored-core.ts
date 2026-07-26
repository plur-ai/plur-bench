/**
 * `vendored-core` retrieval strategy — PLUR core's vendored retrieval, run
 * in-process.
 *
 * This is a *verbatim* lift of the retrieval block that used to be inlined in
 * `benchmark/per-question.ts`. It is the default strategy and the one every
 * published plur-bench number was measured with, so it must stay
 * bit-for-bit behaviour-preserving:
 *
 *   - bm25   : searchEngrams(corpus, query, topK)
 *   - hybrid : fetchN = topK
 *   - rerank : fetchN = max(topK, 50)
 *   - BM25 leg overfetches min(|corpus|, fetchN * 3)
 *   - vector leg takes the top min(|corpus|, fetchN * 2) by cosine
 *   - both legs fused with rrfMerge (RRF k=60), rerank applied to the fused
 *     list, then sliced to topK.
 *
 * `benchmark/retrieval-strategy.test.ts` pins that equivalence against a
 * standalone copy of the pre-refactor code.
 */
import { searchEngrams, engramSearchText } from '../src/plur-core/fts.js'
import { rrfMerge, applyReranker } from '../src/plur-core/hybrid-search.js'
import type { Engram } from '../src/plur-core/schemas/engram.js'
import type { EmbedderAdapter } from '../src/plur-core/embedders/types.js'
import type { RerankerAdapter } from '../src/plur-core/rerankers/types.js'
import type { RetrievalStrategy, StrategyDeps, StrategyMode } from './retrieval-strategy.js'

/** Cosine similarity over two Float32Arrays. Moved verbatim out of
 *  per-question.ts — the epsilon in the denominator keeps a zero vector from
 *  producing NaN. */
export function cosineSim(a: Float32Array, b: Float32Array): number {
  let dot = 0, na = 0, nb = 0
  const n = Math.min(a.length, b.length)
  for (let i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12)
}

export class VendoredCoreStrategy implements RetrievalStrategy {
  readonly name = 'vendored-core'

  private engrams: Engram[] = []
  private readonly embedder: EmbedderAdapter | null
  private readonly reranker: RerankerAdapter | null

  constructor(deps: StrategyDeps = {}) {
    this.embedder = deps.embedder ?? null
    this.reranker = deps.reranker ?? null
  }

  /**
   * "Indexing" for an in-process strategy is holding the corpus. Deliberately
   * O(1): the harness times only `search()`, and before the refactor the timed
   * region covered embedding + BM25 + fusion + rerank. Doing real work here
   * would move cost out of the measured window and silently change every
   * reported latency.
   */
  async prepare(engrams: Engram[]): Promise<void> {
    this.engrams = engrams
  }

  async search(query: string, topK: number, mode: StrategyMode): Promise<Engram[]> {
    const engrams = this.engrams
    if (mode === 'bm25') {
      return searchEngrams(engrams, query, topK)
    }

    const adapter = this.embedder
    if (!adapter) {
      throw new Error(`[vendored-core] --mode ${mode} needs an embedder; none was supplied`)
    }

    const fetchN = mode === 'rerank' ? Math.max(topK, 50) : topK
    const bm25 = searchEngrams(engrams, query, Math.min(engrams.length, fetchN * 3))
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
      const reranker = this.reranker
      if (!reranker) {
        throw new Error('[vendored-core] --mode rerank needs a reranker; none was supplied')
      }
      const reranked = await applyReranker(merged, query, { reranker })
      return reranked.engrams.slice(0, topK)
    }
    return merged.slice(0, topK)
  }

  /** Drop the corpus reference so a long run does not pin every question's
   *  engrams in memory via this instance. */
  async teardown(): Promise<void> {
    this.engrams = []
  }
}
