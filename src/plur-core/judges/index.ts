/**
 * Judge factory (#10) — one uniform interface across providers, mirroring
 * `embedders/` and `rerankers/`. Selecting a judge is config-only:
 *
 *   PLUR_JUDGE=openai            # default; requires OPENAI_API_KEY
 *   PLUR_JUDGE=mock              # offline, deterministic (tests/CI)
 *   PLUR_JUDGE=anthropic         # stub until implemented
 *   PLUR_JUDGE_MODEL=gpt-4o      # override judge model
 *   PLUR_ANSWER_MODEL=gpt-4o-mini# override answer-generation model
 *
 * Swapping the judge never touches call sites — that is the whole point.
 */
import { logger } from '../logger.js'
import type { Judge, AnswerGenerator } from './types.js'
import {
  makeOpenAIJudge,
  makeOpenAIAnswerGenerator,
  DEFAULT_JUDGE_MODEL,
  DEFAULT_ANSWER_MODEL,
} from './openai.js'
import { makeAnthropicJudge, makeAnthropicAnswerGenerator } from './anthropic.js'
import { makeMockJudge, makeMockAnswerGenerator } from './mock.js'

export type { Judge, JudgeVerdict, AnswerGenerator, AnswerResult } from './types.js'

export const JUDGE_NAMES = ['openai', 'anthropic', 'mock'] as const
export type JudgeName = typeof JUDGE_NAMES[number]

export const DEFAULT_JUDGE: JudgeName = 'openai'

/** Resolve the judge provider from PLUR_JUDGE; warn-and-default on unknown. */
let warnedUnknown = false
export function resolveJudgeName(env: NodeJS.ProcessEnv = process.env): JudgeName {
  const raw = env.PLUR_JUDGE?.trim()
  if (!raw) return DEFAULT_JUDGE
  if (JUDGE_NAMES.includes(raw as JudgeName)) return raw as JudgeName
  if (!warnedUnknown) {
    logger.warning(`[judges] PLUR_JUDGE="${raw}" not recognised. Falling back to "${DEFAULT_JUDGE}". Known: ${JUDGE_NAMES.join(', ')}`)
    warnedUnknown = true
  }
  return DEFAULT_JUDGE
}

/** Judge model id: PLUR_JUDGE_MODEL override, else provider default. */
export function resolveJudgeModel(env: NodeJS.ProcessEnv = process.env): string {
  return env.PLUR_JUDGE_MODEL?.trim() || DEFAULT_JUDGE_MODEL
}

/** Answer-generation model id: PLUR_ANSWER_MODEL override, else provider default. */
export function resolveAnswerModel(env: NodeJS.ProcessEnv = process.env): string {
  return env.PLUR_ANSWER_MODEL?.trim() || DEFAULT_ANSWER_MODEL
}

/** Build a judge by name. `renderPrompt` formats the versioned judge prompt. */
export function getJudge(
  name: JudgeName,
  renderPrompt: (question: string, gold: string, prediction: string) => string,
  model?: string,
): Judge {
  switch (name) {
    case 'openai': return makeOpenAIJudge(renderPrompt, model ?? resolveJudgeModel())
    case 'anthropic': return makeAnthropicJudge()
    case 'mock': return makeMockJudge()
    default: {
      const _exhaustive: never = name
      throw new Error(`Unhandled judge name: ${String(_exhaustive)}`)
    }
  }
}

/** Build an answer generator by name. */
export function getAnswerGenerator(name: JudgeName, model?: string): AnswerGenerator {
  switch (name) {
    case 'openai': return makeOpenAIAnswerGenerator(model ?? resolveAnswerModel())
    case 'anthropic': return makeAnthropicAnswerGenerator()
    case 'mock': return makeMockAnswerGenerator()
    default: {
      const _exhaustive: never = name
      throw new Error(`Unhandled answer generator name: ${String(_exhaustive)}`)
    }
  }
}

/** Reset the unknown-env warning latch. Test-only. */
export function _resetJudgeWarnings(): void {
  warnedUnknown = false
}
