/**
 * Mock judge + answer generator (#10).
 *
 * Deterministic, offline, no API key — so `--scoring llm_judge` can be unit
 * tested and smoke-run in CI without network or cost. This is what keeps the
 * "no test/CI path requires an API key" decision true.
 *
 *   - Answer generator: returns the retrieved context verbatim as the prediction
 *     (the gold answer, if present in the corpus, will appear in the context).
 *   - Judge: CORRECT iff the normalized gold answer is a substring of the
 *     normalized prediction. Trivial, but exercises the full gen→judge→aggregate
 *     path end to end.
 */
import type { Judge, JudgeVerdict, AnswerGenerator, AnswerResult } from './types.js'

const norm = (s: string): string => s.toLowerCase().replace(/\s+/g, ' ').trim()

export function makeMockAnswerGenerator(): AnswerGenerator {
  return {
    name: 'mock',
    model: 'mock-answer',
    async answer(_question: string, context: string): Promise<AnswerResult> {
      return { answer: context, tokens_in: 0, tokens_out: 0 }
    },
  }
}

export function makeMockJudge(): Judge {
  return {
    name: 'mock',
    model: 'mock-judge',
    async judge(_question: string, goldAnswer: string, prediction: string): Promise<JudgeVerdict> {
      const correct = norm(prediction).includes(norm(goldAnswer)) && norm(goldAnswer).length > 0
      return { correct, tokens_in: 0, tokens_out: 0 }
    },
  }
}
