import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  recallAtK,
  meanReciprocalRank,
  ndcg5ForRank,
  ndcg5,
  estimateCostPer1k,
  computeExtendedMetrics,
} from './extended-metrics.js'

// A fixed 5-query rank list used across the recall/bundle tests:
// first hit at ranks 1, 3, 5, 10, and one miss.
const RANKS = [1, 3, 5, 10, null]

test('recallAtK counts first-hits within K, as a percentage', () => {
  assert.equal(recallAtK(RANKS, 1), 20)  // rank 1 only
  assert.equal(recallAtK(RANKS, 3), 40)  // ranks 1, 3
  assert.equal(recallAtK(RANKS, 5), 60)  // ranks 1, 3, 5
  assert.equal(recallAtK(RANKS, 10), 80) // ranks 1, 3, 5, 10
  assert.equal(recallAtK([], 5), 0)
})

test('meanReciprocalRank averages 1/rank; a miss contributes 0', () => {
  assert.equal(meanReciprocalRank([1, 2, null, null]), (1 + 0.5) / 4)
  assert.equal(meanReciprocalRank([1, 1, 1]), 1)
  assert.equal(meanReciprocalRank([]), 0)
})

test('ndcg5ForRank: 1 at rank 1, 0 beyond rank 5 or on a miss', () => {
  assert.equal(ndcg5ForRank(1), 1)                 // 1 / log2(2)
  assert.equal(ndcg5ForRank(3), 1 / Math.log2(4))  // 0.5
  assert.equal(ndcg5ForRank(5), 1 / Math.log2(6))
  assert.equal(ndcg5ForRank(6), 0)
  assert.equal(ndcg5ForRank(null), 0)
})

test('ndcg5 averages per-query nDCG', () => {
  assert.equal(ndcg5([1, 1]), 1)
  assert.equal(ndcg5([1, null]), 0.5)
})

test('estimateCostPer1k: 0 for local embedders, rate for a remote one', () => {
  assert.equal(estimateCostPer1k('minilm'), 0)
  assert.equal(estimateCostPer1k('bge-small'), 0)
  assert.equal(estimateCostPer1k('embedding-gemma'), 0)
  assert.equal(estimateCostPer1k('openai-3-large'), 0.13)
})

test('computeExtendedMetrics bundles every metric', () => {
  const m = computeExtendedMetrics(RANKS)
  assert.equal(m.r1, 20)
  assert.equal(m.r3, 40)
  assert.equal(m.r5, 60)
  assert.equal(m.r10, 80)
  assert.equal(m.mrr, (1 + 1 / 3 + 1 / 5 + 1 / 10) / 5)
  assert.ok(m.ndcg5 > 0 && m.ndcg5 <= 1)
  assert.equal(m.cost_usd_per_1k, 0)
})
