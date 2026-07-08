/**
 * Extended retrieval metrics: R@3, MRR, nDCG@5, and estimated per-1k cost.
 *
 * Ported from plur-ai/plur#511, which addressed plur-ai/plur#222. plur-bench's main harness
 * (benchmark/per-question.ts) already reports R@1/R@5/R@10 and token cost; these
 * functions add the metrics #511 introduced so the same numbers can be produced
 * here rather than in the monorepo. They are pure and operate on a list of
 * per-query ranks, where `rank` is the 1-based position of the first relevant
 * result, or null if no relevant result was retrieved within the cutoff.
 *
 * Wiring note: per-question.ts does not yet thread a per-query `rank` into its
 * output, so these are not wired into the live harness yet. Threading rank
 * through (and regenerating docs/reports/2026-07-08-longmemeval-s.md on the
 * full 500-question corpus) is the remaining step, tracked in plur-bench #47. Until then the functions are
 * covered by unit tests and can score any rank list, e.g. from a monorepo run.
 */

export interface ExtendedMetrics {
  r1: number   // Recall@1, as a percentage.
  r3: number   // Recall@3.
  r5: number   // Recall@5.
  r10: number  // Recall@10.
  mrr: number  // Mean Reciprocal Rank, in [0, 1].
  ndcg5: number            // nDCG@5: binary relevance, single relevant item (IDCG = 1).
  cost_usd_per_1k: number  // Estimated USD per 1 000 queries; 0 for local embedders.
}

/** Recall@K: fraction of queries whose first hit is within the top K, as a percentage. */
export function recallAtK(ranks: Array<number | null>, k: number): number {
  if (ranks.length === 0) return 0
  const hits = ranks.filter(r => r !== null && r <= k).length
  return (hits / ranks.length) * 100
}

/** Mean Reciprocal Rank = mean(1 / rank); a miss (null) contributes 0. */
export function meanReciprocalRank(ranks: Array<number | null>): number {
  if (ranks.length === 0) return 0
  const sum = ranks.reduce((acc: number, r) => acc + (r !== null ? 1 / r : 0), 0)
  return sum / ranks.length
}

/** nDCG@5 for one query: binary relevance, one relevant item, IDCG = 1. */
export function ndcg5ForRank(rank: number | null): number {
  if (rank === null || rank > 5) return 0
  return 1 / Math.log2(rank + 1)
}

/** Mean nDCG@5 across queries. */
export function ndcg5(ranks: Array<number | null>): number {
  if (ranks.length === 0) return 0
  const sum = ranks.reduce((acc: number, r) => acc + ndcg5ForRank(r), 0)
  return sum / ranks.length
}

// Local embedders (minilm, bge-small, bge-base, embedding-gemma) cost nothing.
// A remote embedder is billed at its token rate once it is a first-class option
// (issue #44). Rate is USD per 1M tokens.
const REMOTE_EMBEDDER_RATES: Record<string, number> = {
  'openai-3-large': 0.13,
}

/** Estimated USD cost per 1 000 queries; 0 for any local embedder. */
export function estimateCostPer1k(embedder: string): number {
  return REMOTE_EMBEDDER_RATES[embedder] ?? 0
}

/** All extended metrics for a list of per-query ranks. */
export function computeExtendedMetrics(
  ranks: Array<number | null>,
  embedder = 'local',
): ExtendedMetrics {
  return {
    r1: recallAtK(ranks, 1),
    r3: recallAtK(ranks, 3),
    r5: recallAtK(ranks, 5),
    r10: recallAtK(ranks, 10),
    mrr: meanReciprocalRank(ranks),
    ndcg5: ndcg5(ranks),
    cost_usd_per_1k: estimateCostPer1k(embedder),
  }
}

// CLI: score a JSON file of per-query results. Accepts either a top-level array
// or an object with a `results` array; each row must carry a `rank` field
// (1-based, or null for a miss). Usage:
//   npx tsx benchmark/extended-metrics.ts <results.json> [embedder]
async function main(): Promise<void> {
  const [file, embedder = 'local'] = process.argv.slice(2)
  if (!file) {
    console.error('usage: tsx benchmark/extended-metrics.ts <results.json> [embedder]')
    process.exit(1)
  }
  const fs = await import('node:fs')
  const raw = JSON.parse(fs.readFileSync(file, 'utf-8'))
  const rows: Array<{ rank?: number | null }> = Array.isArray(raw) ? raw : (raw.results ?? [])
  if (!rows.length || !('rank' in rows[0])) {
    console.error('input needs an array of per-query objects, each carrying a `rank` (1-based, or null for a miss)')
    process.exit(1)
  }
  const ranks = rows.map(r => (r.rank == null ? null : r.rank))
  console.log(JSON.stringify(computeExtendedMetrics(ranks, embedder), null, 2))
}

// Run only when invoked directly, not when imported by the test file.
if (process.argv[1]?.includes('extended-metrics.ts') && !process.argv[1]?.includes('.test.')) {
  void main()
}
