/**
 * Retrieval strategy interface — the seam that lets plur-bench measure
 * *different retrieval backends* under one unchanged methodology.
 *
 * Why this exists
 * ---------------
 * `per-question.ts` used to inline PLUR core's vendored retrieval (BM25 →
 * embeddings → RRF → reranker) directly in the scoring loop. That meant the
 * harness could only ever measure vendored core, so the published LongMemEval
 * numbers described core — not what a PLUR Enterprise customer actually runs.
 *
 * A strategy owns *only* retrieval: "given this question's corpus, return the
 * ranked engrams". Everything downstream — session mapping, Recall@K, the
 * methodology block, the manifest — stays in `per-question.ts` and is shared
 * by every backend. Swapping the engine can therefore never move the scoring
 * goalposts.
 *
 * Lifecycle, once per question:
 *
 *   await strategy.prepare(engrams)     // index / ingest this question's corpus
 *   const ranked = await strategy.search(q, topK, mode)   // TIMED
 *   await strategy.teardown()           // release per-question resources
 *
 * Only `search()` is inside the harness's latency measurement. `prepare()` is
 * the indexing cost (for the in-process strategy it is a pointer assignment;
 * for a remote strategy it is corpus ingestion) and must not be charged to
 * query latency.
 *
 * Contract for implementations:
 *   - `search()` returns engrams *identical by `id`* to those handed to
 *     `prepare()`, best first, at most `topK` long. The harness maps
 *     `engram.id → session` to score Recall@K, so an id it does not recognise
 *     scores as a miss (which is the honest outcome for a backend that
 *     surfaced something that is not in this question's corpus).
 *   - `prepare()`/`teardown()` must be safe to call repeatedly; one instance
 *     serves every question in a run.
 */
import type { Engram } from '../src/plur-core/schemas/engram.js'
import type { EmbedderAdapter } from '../src/plur-core/embedders/types.js'
import type { RerankerAdapter } from '../src/plur-core/rerankers/types.js'

/** Retrieval modes a strategy must serve. Mirrors the harness `--mode` values
 *  minus the control baselines, which do no retrieval at all. */
export type StrategyMode = 'bm25' | 'hybrid' | 'rerank'

export interface RetrievalStrategy {
  readonly name: string
  /** Called once per question with that question's corpus. */
  prepare(engrams: Engram[]): Promise<void>
  /** Return ranked engrams, best first. */
  search(query: string, topK: number, mode: StrategyMode): Promise<Engram[]>
  /** Release any per-question resources. */
  teardown(): Promise<void>
}

/** Strategies selectable with `--strategy`. */
export const STRATEGY_NAMES = ['vendored-core', 'enterprise-http'] as const
export type StrategyName = typeof STRATEGY_NAMES[number]

/** The default: PLUR core's vendored retrieval, in-process. Every number
 *  published before the strategy interface existed was measured with this. */
export const DEFAULT_STRATEGY: StrategyName = 'vendored-core'

export const isStrategyName = (s: string): s is StrategyName =>
  (STRATEGY_NAMES as readonly string[]).includes(s)

/**
 * True when the strategy runs retrieval in-process and therefore needs the
 * harness to load local embedder / reranker models. A remote strategy does its
 * own embedding server-side, so loading a local model would just burn a few
 * hundred MB and a model download for nothing.
 */
export function strategyUsesLocalModels(strategy: StrategyName): boolean {
  return strategy === 'vendored-core'
}

/**
 * `system.name` for the run methodology.
 *
 * MUST return the pre-refactor value ('plur') for the default strategy:
 * `system.name` feeds `methodologyFingerprint()` → `methodologyHash()`, and a
 * changed hash invalidates every previously published number *and* rejects
 * every existing checkpoint directory on resume. Only a non-default strategy
 * perturbs the hash — which is correct, because it is a different system
 * under test.
 */
export function strategySystemName(strategy: StrategyName): string {
  return strategy === DEFAULT_STRATEGY ? 'plur' : `plur:${strategy}`
}

/**
 * Extra `system.adapter_config` entries contributed by the strategy. Empty for
 * the default, for the same hash-stability reason as `strategySystemName`.
 */
export function strategyAdapterConfig(strategy: StrategyName): Record<string, unknown> {
  return strategy === DEFAULT_STRATEGY ? {} : { retrieval_strategy: strategy }
}

/** Dependencies a strategy may need. Local models are only ever populated for
 *  strategies where `strategyUsesLocalModels()` is true. */
export interface StrategyDeps {
  embedder?: EmbedderAdapter | null
  reranker?: RerankerAdapter | null
}

/**
 * Build a strategy by name.
 *
 * Implementations are imported lazily so selecting `vendored-core` never pulls
 * the HTTP client (and vice versa) into a run that does not use it.
 */
export async function createStrategy(
  strategy: StrategyName,
  deps: StrategyDeps = {},
): Promise<RetrievalStrategy> {
  switch (strategy) {
    case 'vendored-core': {
      const { VendoredCoreStrategy } = await import('./strategy-vendored-core.js')
      return new VendoredCoreStrategy(deps)
    }
    case 'enterprise-http': {
      const { EnterpriseHttpStrategy } = await import('./strategy-enterprise-http.js')
      return EnterpriseHttpStrategy.fromEnv()
    }
  }
}
