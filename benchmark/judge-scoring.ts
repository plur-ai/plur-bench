/**
 * LLM-judge scoring orchestration (#10).
 *
 * Pure, provider-agnostic glue between retrieval and the judge: format the
 * retrieved units into a context block, generate a predicted answer, judge it
 * against the gold answer, and aggregate per-question verdicts into accuracy
 * (mean ± SD across runs). Providers (OpenAI / mock) are injected, so this whole
 * module is unit-tested offline.
 */
import * as fs from 'fs'
import * as path from 'path'
import * as crypto from 'crypto'
import { fileURLToPath } from 'url'
import type { Judge, AnswerGenerator } from '../src/plur-core/judges/index.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
export const JUDGE_PROMPT_PATH = path.join(__dirname, '../config/prompts/judge-binary-v1.txt')

/** Load the versioned judge prompt and its sha256 (recorded in the manifest). */
export function loadJudgePrompt(promptPath: string = JUDGE_PROMPT_PATH): { template: string; sha256: string } {
  const template = fs.readFileSync(promptPath, 'utf8')
  const sha256 = crypto.createHash('sha256').update(template).digest('hex')
  return { template, sha256 }
}

/** Fill the {{question}} / {{gold}} / {{prediction}} placeholders (literal replace). */
export function renderJudgePrompt(template: string, question: string, gold: string, prediction: string): string {
  return template
    .split('{{question}}').join(question)
    .split('{{gold}}').join(gold)
    .split('{{prediction}}').join(prediction)
}

/** Format retrieved unit texts into a numbered context block for the answer model. */
export function formatContext(units: string[]): string {
  return units.map((u, i) => `[${i + 1}] ${u}`).join('\n')
}

export interface JudgedQuestion {
  correct: boolean
  prediction: string
  tokens_in: number
  tokens_out: number
}

/** Generate an answer from the context, then judge it against the gold answer. */
export async function judgeQuestion(opts: {
  question: string
  gold: string
  contextUnits: string[]
  answerGen: AnswerGenerator
  judge: Judge
}): Promise<JudgedQuestion> {
  const context = formatContext(opts.contextUnits)
  const gen = await opts.answerGen.answer(opts.question, context)
  const verdict = await opts.judge.judge(opts.question, opts.gold, gen.answer)
  return {
    correct: verdict.correct,
    prediction: gen.answer,
    tokens_in: (gen.tokens_in ?? 0) + (verdict.tokens_in ?? 0),
    tokens_out: (gen.tokens_out ?? 0) + (verdict.tokens_out ?? 0),
  }
}

export function mean(xs: number[]): number {
  if (xs.length === 0) return 0
  return xs.reduce((a, b) => a + b, 0) / xs.length
}

/** Population standard deviation (0 for <2 samples). */
export function stddev(xs: number[]): number {
  if (xs.length < 2) return 0
  const m = mean(xs)
  return Math.sqrt(mean(xs.map(x => (x - m) ** 2)))
}

export interface AccuracyAggregate {
  mean: number
  sd: number
  runs: number
  per_run: number[]
}

/** Aggregate one accuracy figure per run into mean ± SD. */
export function aggregateRuns(perRunAccuracy: number[]): AccuracyAggregate {
  return { mean: mean(perRunAccuracy), sd: stddev(perRunAccuracy), runs: perRunAccuracy.length, per_run: perRunAccuracy }
}
