/**
 * Anthropic judge + answer generator — stub (#10).
 *
 * The judge layer is pluggable so an Anthropic provider drops in without
 * touching call sites. Implementation is deferred (decision: GPT judge only for
 * now); the registry resolves the name so enabling it later is config-only.
 */
import type { Judge, AnswerGenerator } from './types.js'

const NOT_IMPLEMENTED =
  'anthropic judge is not implemented yet (issue #10 ships the OpenAI judge first). Use PLUR_JUDGE=openai or PLUR_JUDGE=mock.'

export function makeAnthropicJudge(): Judge {
  throw new Error(NOT_IMPLEMENTED)
}

export function makeAnthropicAnswerGenerator(): AnswerGenerator {
  throw new Error(NOT_IMPLEMENTED)
}
