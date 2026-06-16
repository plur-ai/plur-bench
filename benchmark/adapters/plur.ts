/**
 * PLUR adapter (#15) — the first MemorySystem adapter and the zero-score-drift
 * reference. It wraps PLUR's vendored production retrieval (searchEngrams, the
 * hybrid RRF merge, applyReranker) behind the adapter interface, building search
 * units with the SHARED engram constructor so it is identical-by-construction to
 * the inline per-question path it replaces.
 *
 * No external dependencies, fully local, deterministic.
 */
import { searchEngrams, engramSearchText } from '../../src/plur-core/fts.js'
import { rrfMerge, applyReranker } from '../../src/plur-core/hybrid-search.js'
import { getReranker } from '../../src/plur-core/rerankers/index.js'
import { getEmbedder } from '../../src/plur-core/embedders/index.js'
import type { Engram } from '../../src/plur-core/schemas/engram.js'
import { buildEngrams, cosineSim, type Granularity } from '../engrams.js'
import type { AdapterSession, AdapterHit, SearchResult, MemorySystem, AdapterCapabilities } from './types.js'

export type PlurMode = 'bm25' | 'hybrid' | 'rerank'

export interface PlurAdapterOptions {
  mode: PlurMode
  granularity: Granularity
  /** Resolved embedder name (hybrid/rerank only). */
  embedderName?: string | null
  /** Resolved reranker name (rerank only). */
  rerankerName?: string | null
}

/**
 * The PLUR adapter. One instance per question: ingest() builds + (for vector
 * modes) embeds the haystack; search() runs the configured retrieval and returns
 * hits tagged with their session. Mirrors the exact calls the inline harness made.
 */
export class PlurAdapter implements MemorySystem {
  readonly name = 'plur'
  readonly version: string
  readonly capabilities: AdapterCapabilities

  private opts: PlurAdapterOptions
  private embedder: ReturnType<typeof getEmbedder> | null = null
  private reranker: ReturnType<typeof getReranker> | null = null
  private engrams: Engram[] = []
  private idToSession = new Map<string, number>()
  private engramVecs: Float32Array[] | null = null

  constructor(opts: PlurAdapterOptions, version = 'vendored-core') {
    this.opts = opts
    this.version = version
    this.capabilities = {
      timestamps: false, // PLUR retrieval is content-based; timestamps not used as a field
      roles: true,       // roles are preserved in the chunked page
      local: true,
      deterministic: opts.mode !== 'rerank' ? true : true, // all stages are deterministic
      bundledAnswer: false,
    }
    if (opts.mode === 'hybrid' || opts.mode === 'rerank') {
      this.embedder = getEmbedder((opts.embedderName ?? undefined) as never)
    }
    if (opts.mode === 'rerank') {
      this.reranker = getReranker((opts.rerankerName ?? 'bge-reranker-v2-m3') as never)
    }
  }

  async ingest(sessions: AdapterSession[]): Promise<void> {
    // Reconstruct the haystack shape buildEngrams expects, then build units the
    // shared way (identical to the inline harness).
    const haystack_sessions = sessions
      .slice()
      .sort((a, b) => a.index - b.index)
      .map(s => s.turns.map(t => ({ role: t.role, content: t.content })))
    const built = buildEngrams({ question_id: 'adapter', haystack_sessions }, this.opts.granularity)
    this.engrams = built.engrams
    this.idToSession = new Map()
    built.engrams.forEach((e, i) => this.idToSession.set(e.id, built.engramSession[i]))
    this.engramVecs = null
    if (this.embedder) {
      const texts = this.engrams.map(engramSearchText)
      this.engramVecs = await this.embedder.embedBatch(texts)
    }
  }

  async search(query: string, k: number): Promise<SearchResult> {
    let results: Engram[] = []
    if (this.opts.mode === 'bm25') {
      results = searchEngrams(this.engrams, query, k)
    } else {
      const fetchN = this.opts.mode === 'rerank' ? Math.max(k, 50) : k
      const bm25 = searchEngrams(this.engrams, query, Math.min(this.engrams.length, fetchN * 3))
      const queryVec = await this.embedder!.embed(query)
      const vecScores: Array<{ engram: Engram; score: number }> = []
      for (let i = 0; i < this.engrams.length; i++) {
        vecScores.push({ engram: this.engrams[i], score: cosineSim(queryVec, this.engramVecs![i]) })
      }
      vecScores.sort((a, b) => b.score - a.score)
      const vecTop = vecScores.slice(0, Math.min(this.engrams.length, fetchN * 2)).map(s => s.engram)
      const merged = rrfMerge([bm25, vecTop])
      if (this.opts.mode === 'rerank') {
        const reranked = await applyReranker(merged, query, { reranker: this.reranker! })
        results = reranked.engrams.slice(0, k)
      } else {
        results = merged.slice(0, k)
      }
    }
    // Rank-based synthetic score (only ordering is meaningful, matching the
    // inline path which used order alone).
    const hits: AdapterHit[] = results.map((r, rank) => ({
      text: (r.statement ?? '').trim(),
      session: this.idToSession.get(r.id) ?? -1,
      score: 1 / (rank + 1),
    }))
    return { hits }
  }

  async reset(): Promise<void> {
    this.engrams = []
    this.idToSession = new Map()
    this.engramVecs = null
  }
}
