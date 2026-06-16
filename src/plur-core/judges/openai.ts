/**
 * OpenAI judge + answer generator (#10).
 *
 * Minimal `fetch` POST to the Chat Completions API — no SDK dependency, same
 * posture as the openai-3-large embedder. Opt-in and paid: requires a valid
 * `OPENAI_API_KEY`. Used only in `--scoring llm_judge` mode; the default
 * `canonical_doc` scoring never touches the network.
 */
import type { Judge, JudgeVerdict, AnswerGenerator, AnswerResult } from './types.js'

const ENDPOINT = 'https://api.openai.com/v1/chat/completions'

export const DEFAULT_JUDGE_MODEL = 'gpt-4o'
export const DEFAULT_ANSWER_MODEL = 'gpt-4o-mini'

function readApiKey(): string {
  const key = process.env.OPENAI_API_KEY
  if (!key || key.trim() === '') {
    throw new Error(
      'llm_judge scoring requires OPENAI_API_KEY. Set it (export OPENAI_API_KEY=sk-...), pick a different judge (PLUR_JUDGE=mock for offline), or use --scoring canonical_doc.',
    )
  }
  return key
}

interface ChatUsage { prompt_tokens?: number; completion_tokens?: number }

async function chat(model: string, system: string, user: string, maxTokens: number): Promise<{ text: string; usage: ChatUsage }> {
  const key = readApiKey()
  const res = await fetch(ENDPOINT, {
    method: 'POST',
    headers: { 'content-type': 'application/json', authorization: `Bearer ${key}` },
    body: JSON.stringify({
      model,
      temperature: 0,
      max_tokens: maxTokens,
      messages: [
        { role: 'system', content: system },
        { role: 'user', content: user },
      ],
    }),
  })
  if (!res.ok) {
    const body = await res.text().catch(() => '')
    throw new Error(`openai chat failed: HTTP ${res.status} ${res.statusText}${body ? ` — ${body.slice(0, 200)}` : ''}`)
  }
  const json = (await res.json()) as { choices?: Array<{ message?: { content?: string } }>; usage?: ChatUsage }
  const text = json.choices?.[0]?.message?.content ?? ''
  return { text, usage: json.usage ?? {} }
}

const ANSWER_SYSTEM =
  'You answer the question using only the provided context. Be concise and factual. If the context does not contain the answer, say you do not know.'

/** Build an OpenAI answer generator. `promptTemplate` formats (question, context). */
export function makeOpenAIAnswerGenerator(model: string = DEFAULT_ANSWER_MODEL): AnswerGenerator {
  return {
    name: 'openai',
    model,
    async answer(question: string, context: string): Promise<AnswerResult> {
      const user = `Context:\n${context}\n\nQuestion: ${question}`
      const { text, usage } = await chat(model, ANSWER_SYSTEM, user, 512)
      return { answer: text.trim(), tokens_in: usage.prompt_tokens, tokens_out: usage.completion_tokens }
    },
  }
}

/**
 * Build an OpenAI judge. `renderPrompt` turns (question, gold, prediction) into
 * the user message — supplied by the caller so the versioned prompt file is the
 * single source of truth (and its sha256 is recorded in the manifest).
 */
export function makeOpenAIJudge(
  renderPrompt: (question: string, gold: string, prediction: string) => string,
  model: string = DEFAULT_JUDGE_MODEL,
): Judge {
  return {
    name: 'openai',
    model,
    async judge(question: string, goldAnswer: string, prediction: string): Promise<JudgeVerdict> {
      const user = renderPrompt(question, goldAnswer, prediction)
      const { text, usage } = await chat(model, 'You are a strict grader. Reply with one word.', user, 8)
      const correct = /\bCORRECT\b/i.test(text) && !/\bINCORRECT\b/i.test(text)
      return { correct, tokens_in: usage.prompt_tokens, tokens_out: usage.completion_tokens }
    },
  }
}
