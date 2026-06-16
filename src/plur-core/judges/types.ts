/**
 * Judge + answer-generation interfaces for end-to-end LLM-judge scoring (#10).
 *
 * The field's headline numbers (mem0, Zep, Letta, Supermemory, Mastra) are
 * end-to-end LLM-judge *accuracy*, not retrieval R@K. To be comparable,
 * plur-bench needs to (1) generate an answer from the retrieved context with an
 * answer model, then (2) have a judge model rule it correct/incorrect against
 * the gold answer.
 *
 * Both stages sit behind these interfaces so providers (OpenAI now, Anthropic
 * later, a mock for offline tests) drop in via the `judges/` registry without
 * touching call sites — mirroring `embedders/` and `rerankers/`.
 *
 * Token counters are best-effort (providers that return usage populate them);
 * they feed the cost block in the run manifest.
 */

/** Outcome of judging one prediction against the gold answer. */
export interface JudgeVerdict {
  correct: boolean
  tokens_in?: number
  tokens_out?: number
}

/** A binary correctness judge over (question, goldAnswer, prediction). */
export interface Judge {
  /** Provider family name (openai | anthropic | mock). */
  readonly name: string
  /** Concrete model id used, e.g. "gpt-4o". */
  readonly model: string
  judge(question: string, goldAnswer: string, prediction: string): Promise<JudgeVerdict>
}

/** A predicted answer plus best-effort token usage. */
export interface AnswerResult {
  answer: string
  tokens_in?: number
  tokens_out?: number
}

/** Generates a predicted answer to a question given a retrieved context block. */
export interface AnswerGenerator {
  readonly name: string
  readonly model: string
  answer(question: string, context: string): Promise<AnswerResult>
}
