/**
 * Shared engram construction (extracted in #15 so the per-question harness and
 * the PLUR adapter build search units from a haystack *identically* — the
 * zero-score-drift requirement is met by construction, not by parallel code).
 */
import type { Engram } from '../src/plur-core/schemas/engram.js'
import { chunkText } from './chunker.js'

/**
 * How each conversation is sliced into search units — the lever that makes
 * numbers comparable to gbrain:
 *   - 'turn'    : one unit per message (PLUR's original default)
 *   - 'chunk'   : one page per session, sliced into 300-word chunks — MATCHES gbrain
 *   - 'session' : one unit per whole session (truncates at the embedder limit;
 *                 a clean control only for bm25)
 */
export type Granularity = 'turn' | 'chunk' | 'session'

/** Cosine similarity of two vectors (epsilon-guarded). */
export function cosineSim(a: Float32Array, b: Float32Array): number {
  let dot = 0, na = 0, nb = 0
  const n = Math.min(a.length, b.length)
  for (let i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12)
}

export function makeEngram(idCounter: number, statement: string, source: string): Engram {
  return {
    id: `pq-${idCounter}`,
    version: 1,
    status: 'active',
    consolidated: false,
    type: 'behavioral',
    scope: 'global',
    visibility: 'private',
    statement,
    source,
    derivation_count: 0,
    pack: null,
    abstract: null,
    derived_from: null,
    knowledge_type: { memory_class: 'semantic', cognitive_level: 'apply' },
    tags: [],
    activation: {
      retrieval_strength: 0.7,
      storage_strength: 1,
      frequency: 0,
      last_accessed: new Date().toISOString().slice(0, 10),
    },
    associations: [],
    feedback_signals: { positive: 0, negative: 0, neutral: 0 },
  } as unknown as Engram
}

/**
 * Turn a haystack into search units at the requested granularity. Returns the
 * engrams plus, for each, the 1-based session it came from (what scoring checks
 * against the answer sessions). Exported for unit testing.
 */
export function buildEngrams(
  q: { question_id: string; haystack_sessions: Array<Array<{ role?: string; content?: string }>> },
  granularity: Granularity,
): { engrams: Engram[]; engramSession: number[] } {
  const engrams: Engram[] = []
  const engramSession: number[] = []
  let counter = 0

  for (let si = 0; si < q.haystack_sessions.length; si++) {
    const sessNum = si + 1
    const src = `pq:${q.question_id}:s${sessNum}`

    if (granularity === 'turn') {
      for (const turn of q.haystack_sessions[si]) {
        const content = (turn?.content ?? '').trim()
        if (!content) continue
        engrams.push(makeEngram(counter++, content, src))
        engramSession.push(sessNum)
      }
      continue
    }

    // 'chunk' and 'session': glue the session's messages into one role-tagged
    // page, the way gbrain stores one markdown page per session.
    const page = q.haystack_sessions[si]
      .map(t => {
        const content = (t?.content ?? '').trim()
        if (!content) return ''
        const role = (t?.role ?? '').trim()
        return role ? `${role}: ${content}` : content
      })
      .filter(Boolean)
      .join('\n\n')
    if (!page) continue

    const units = granularity === 'chunk' ? chunkText(page) : [page]
    for (const u of units) {
      engrams.push(makeEngram(counter++, u, src))
      engramSession.push(sessNum)
    }
  }

  return { engrams, engramSession }
}
