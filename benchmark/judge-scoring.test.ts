/**
 * Tests for LLM-judge scoring (#10).
 * Run with: npm test
 *
 * Exercises the full gen→judge→aggregate path with the offline mock providers
 * and hand-written fakes — no network, no API key. Covers prompt rendering,
 * context formatting, the judge verdict path, and accuracy mean ± SD.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  loadJudgePrompt,
  renderJudgePrompt,
  formatContext,
  judgeQuestion,
  mean,
  stddev,
  aggregateRuns,
} from './judge-scoring.ts'
import { makeMockJudge, makeMockAnswerGenerator } from '../src/plur-core/judges/mock.ts'
import { getJudge, getAnswerGenerator, resolveJudgeName, resolveJudgeModel, resolveAnswerModel } from '../src/plur-core/judges/index.ts'
import type { Judge, AnswerGenerator } from '../src/plur-core/judges/index.ts'

test('loadJudgePrompt returns the versioned template with a stable sha256', () => {
  const { template, sha256 } = loadJudgePrompt()
  assert.match(template, /CORRECT or INCORRECT/)
  assert.match(sha256, /^[0-9a-f]{64}$/)
  assert.equal(loadJudgePrompt().sha256, sha256) // stable
})

test('renderJudgePrompt fills all placeholders literally', () => {
  const out = renderJudgePrompt('Q: {{question}} | G: {{gold}} | P: {{prediction}}', 'cap?', 'Paris', 'Paris!')
  assert.equal(out, 'Q: cap? | G: Paris | P: Paris!')
})

test('formatContext numbers the units', () => {
  assert.equal(formatContext(['alpha', 'beta']), '[1] alpha\n[2] beta')
})

test('mock answer generator returns the context; mock judge substring-matches gold', async () => {
  const gen = makeMockAnswerGenerator()
  const judge = makeMockJudge()
  const r = await judgeQuestion({
    question: 'What is the capital of France?',
    gold: 'Paris',
    contextUnits: ['The capital of France is Paris.'],
    answerGen: gen,
    judge,
  })
  assert.equal(r.correct, true)
})

test('judge returns incorrect when gold is absent from the context', async () => {
  const r = await judgeQuestion({
    question: 'capital?',
    gold: 'Paris',
    contextUnits: ['weather chatter, nothing useful'],
    answerGen: makeMockAnswerGenerator(),
    judge: makeMockJudge(),
  })
  assert.equal(r.correct, false)
})

test('judgeQuestion sums tokens from both stages', async () => {
  const gen: AnswerGenerator = { name: 'f', model: 'm', async answer() { return { answer: 'Paris', tokens_in: 10, tokens_out: 4 } } }
  const judge: Judge = { name: 'f', model: 'm', async judge() { return { correct: true, tokens_in: 7, tokens_out: 1 } } }
  const r = await judgeQuestion({ question: 'q', gold: 'Paris', contextUnits: ['x'], answerGen: gen, judge })
  assert.equal(r.tokens_in, 17)
  assert.equal(r.tokens_out, 5)
})

test('mean and stddev', () => {
  assert.equal(mean([]), 0)
  assert.equal(mean([1, 2, 3]), 2)
  assert.equal(stddev([5]), 0) // <2 samples
  assert.equal(stddev([2, 4, 4, 4, 5, 5, 7, 9]), 2) // textbook population SD
})

test('aggregateRuns reports mean ± SD and keeps per-run values', () => {
  const agg = aggregateRuns([0.9, 1.0, 0.8])
  assert.ok(Math.abs(agg.mean - 0.9) < 1e-9)
  assert.equal(agg.runs, 3)
  assert.deepEqual(agg.per_run, [0.9, 1.0, 0.8])
  assert.ok(agg.sd > 0)
})

test('registry resolves judge/model from env without code change', () => {
  assert.equal(resolveJudgeName({ PLUR_JUDGE: 'mock' } as NodeJS.ProcessEnv), 'mock')
  assert.equal(resolveJudgeName({} as NodeJS.ProcessEnv), 'openai') // default
  assert.equal(resolveJudgeModel({ PLUR_JUDGE_MODEL: 'gpt-4o-2026' } as NodeJS.ProcessEnv), 'gpt-4o-2026')
  assert.equal(resolveJudgeModel({} as NodeJS.ProcessEnv), 'gpt-4o') // default
  assert.equal(resolveAnswerModel({} as NodeJS.ProcessEnv), 'gpt-4o-mini') // default
})

test('getJudge/getAnswerGenerator build the mock provider with no API key', () => {
  const j = getJudge('mock', (q, g, p) => `${q}${g}${p}`)
  const a = getAnswerGenerator('mock')
  assert.equal(j.name, 'mock')
  assert.equal(a.name, 'mock')
})

test('anthropic provider is a stub that throws a clear message', () => {
  assert.throws(() => getJudge('anthropic', () => ''), /not implemented/)
  assert.throws(() => getAnswerGenerator('anthropic'), /not implemented/)
})
