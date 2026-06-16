/**
 * LOCOMO → per-question adapter (#12).
 *
 * LOCOMO ships 10 long multi-session conversations, each with a QA set whose
 * questions carry `evidence` dia-ids pointing at the dialog turns that answer
 * them. We convert each QA into the harness's LMEvalQuestion shape:
 *   - the conversation's sessions become the haystack sessions,
 *   - the sessions referenced by `evidence` become `answer_session_ids`.
 * That single mapping makes BOTH scoring tiers work unchanged — canonical_doc
 * R@K scores session-membership of the evidence, and llm_judge answers from the
 * retrieved turns.
 *
 * IMPORTANT — schema provenance. The field names below follow the
 * snap-research/locomo `locomo10.json` release (the file mem0's paper,
 * arXiv:2504.19413, evaluated on). The data is CC BY-NC 4.0 and is NOT vendored
 * here; confirm the field mapping against the actual release on the first real
 * run. The parser is intentionally tolerant (skips malformed QAs) and is
 * exercised by a synthetic fixture in the same shape.
 *
 * Categories (LOCOMO): 1 multi-hop, 2 temporal-reasoning, 3 open-domain,
 * 4 single-hop, 5 adversarial (no answerable ground truth — mem0 excludes it).
 */
import type { LMEvalQuestion } from './per-question.js'

export const LOCOMO_CATEGORY: Record<number, string> = {
  1: 'multi-hop',
  2: 'temporal-reasoning',
  3: 'open-domain',
  4: 'single-hop',
  5: 'adversarial',
}
export const ADVERSARIAL_CATEGORY = 5

interface LocomoTurn { speaker?: string; text?: string; dia_id?: string }
interface LocomoSample {
  sample_id?: string | number
  conversation?: Record<string, unknown>
  qa?: Array<{ question?: string; answer?: string | number; evidence?: Array<string | number>; category?: number }>
}

/** Sorted session keys ("session_1", "session_2", …) from a conversation blob. */
function sessionKeys(conv: Record<string, unknown>): string[] {
  return Object.keys(conv)
    .filter(k => /^session_\d+$/.test(k) && Array.isArray(conv[k]))
    .sort((a, b) => Number(a.split('_')[1]) - Number(b.split('_')[1]))
}

/** Session number from a dia-id like "D3:7" → 3 (null if unparseable). */
export function evidenceSession(diaId: string | number): number | null {
  const m = String(diaId).match(/D(\d+):/i)
  return m ? Number(m[1]) : null
}

export interface ConvertOptions {
  /** Drop category-5 (adversarial) QAs — mem0's protocol. Default true. */
  excludeAdversarial?: boolean
}

/** Convert parsed LOCOMO samples into LMEvalQuestion[]. */
export function locomoToQuestions(samples: LocomoSample[], opts: ConvertOptions = {}): LMEvalQuestion[] {
  const excludeAdversarial = opts.excludeAdversarial ?? true
  const out: LMEvalQuestion[] = []

  for (const sample of samples) {
    const conv = sample.conversation
    if (!conv) continue
    const keys = sessionKeys(conv)
    if (keys.length === 0) continue

    // sessionNumber → 1-based index into the haystack arrays
    const sessionIndex = new Map<number, number>()
    const haystack_session_ids: string[] = []
    const haystack_sessions: Array<Array<{ role?: string; content?: string }>> = []
    keys.forEach((k, i) => {
      const num = Number(k.split('_')[1])
      sessionIndex.set(num, i + 1)
      haystack_session_ids.push(`s${num}`)
      const turns = (conv[k] as LocomoTurn[]).map(t => ({ role: t.speaker, content: t.text }))
      haystack_sessions.push(turns)
    })

    const sid = String(sample.sample_id ?? out.length)
    ;(sample.qa ?? []).forEach((qa, qi) => {
      const category = qa.category ?? 0
      if (excludeAdversarial && category === ADVERSARIAL_CATEGORY) return
      if (!qa.question) return

      const answerSessions = new Set<string>()
      for (const ev of qa.evidence ?? []) {
        const num = evidenceSession(ev)
        if (num !== null && sessionIndex.has(num)) answerSessions.add(`s${num}`)
      }
      if (answerSessions.size === 0) return // no usable ground truth

      out.push({
        question_id: `${sid}-q${qi}`,
        question_type: LOCOMO_CATEGORY[category] ?? `category-${category}`,
        question: qa.question,
        answer: qa.answer ?? '',
        haystack_session_ids,
        haystack_sessions,
        answer_session_ids: [...answerSessions],
      })
    })
  }
  return out
}

/** Parse a locomo10.json buffer into LMEvalQuestion[]. */
export function parseLocomo(jsonText: string, opts: ConvertOptions = {}): LMEvalQuestion[] {
  const data = JSON.parse(jsonText)
  const samples: LocomoSample[] = Array.isArray(data) ? data : (data.samples ?? [])
  return locomoToQuestions(samples, opts)
}
