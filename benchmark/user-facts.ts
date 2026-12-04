/**
 * User-fact extraction and query rewriting for --mode package (preference work).
 *
 * PLUR's product model is that the agent writes durable facts about the user as
 * engrams (plur_learn) while it works. Package mode stores raw chunks only, so a
 * preference said in passing ("I listen to true crime on my 40-minute commute")
 * is only findable by a question that shares its words. These helpers emulate the
 * write-time step offline, once, into a cache that every run reads.
 *
 * Blindness rules (the benchmark is only fair if these hold):
 * - Fact extraction sees ONE session's user messages and nothing else: never the
 *   question, the answer, the session id, or whether it is an answer session.
 *   The cache is keyed by session id so a session shared by many questions is
 *   extracted once and identically for all of them.
 * - Query rewriting sees only the question text.
 */
import crypto from 'node:crypto'
import fs from 'node:fs'

export const FACTS_PROMPT = `You read the user's own messages from one conversation with an AI assistant and write down durable facts about the user.

Return JSON: {"facts": ["...", "..."]}

Each fact is one self-contained sentence in the third person that starts with "The user", and keeps the concrete specifics (names, places, items, numbers, genres, brands).
Include: preferences and dislikes, interests and hobbies, habits and routines, possessions, work and study, relationships, plans and goals, constraints, and past experiences the user describes.
Skip anything that only describes the request itself, and anything the assistant said.
At most 8 facts. Return {"facts": []} when there is nothing durable.`

export const REWRITE_PROMPT = `A user asks their AI assistant the question below. The assistant has a memory of earlier conversations with this user.

Write ONE line: a search query for that memory, naming the facts about this user (interests, habits, possessions, work, past experiences, plans) and the related topics that would help answer the question in a personalised way. Do not answer the question.

Return JSON: {"query": "..."}`

export interface Turn { role?: string; content?: string }

/** The extractor's input for one session: the user's messages only, in order. */
export function userMessagesText(session: Turn[], maxChars = 24000): string {
  const text = session
    .filter(t => (t?.role ?? '').trim() === 'user')
    .map(t => (t?.content ?? '').trim())
    .filter(Boolean)
    .map(c => `User: ${c}`)
    .join('\n\n')
  return text.length > maxChars ? text.slice(0, maxChars) : text
}

/** Parse the extractor's JSON reply into clean, de-duplicated fact sentences. */
export function parseFacts(raw: string, max = 8): string[] {
  let obj: unknown
  try { obj = JSON.parse(raw) } catch { return [] }
  const facts = (obj as { facts?: unknown })?.facts
  if (!Array.isArray(facts)) return []
  const seen = new Set<string>()
  const out: string[] = []
  for (const f of facts) {
    if (typeof f !== 'string') continue
    const s = f.replace(/\s+/g, ' ').trim()
    if (s.length < 8 || seen.has(s.toLowerCase())) continue
    seen.add(s.toLowerCase())
    out.push(s)
    if (out.length >= max) break
  }
  return out
}

export function parseRewrite(raw: string): string | null {
  try {
    const q = (JSON.parse(raw) as { query?: unknown })?.query
    return typeof q === 'string' && q.trim() ? q.replace(/\s+/g, ' ').trim() : null
  } catch { return null }
}

/**
 * Advice-shaped questions: the user wants a recommendation or opinion, which a
 * memory-backed assistant should personalise. Gate for --profile-recall.
 * Matches on the question text only.
 */
const ADVICE_RE = /\b(recommend\w*|suggest\w*|suggestions?|ideas?|advice|tips?|any (?:good )?(?:recommendations|ideas|suggestions)|what should i|should i|do you think|can you (?:help me )?(?:find|pick|choose)|what (?:would|could) (?:be )?(?:a )?(?:good|nice)|i'?m (?:thinking|looking|planning)|i'?ve been (?:thinking|feeling|wanting))\b/i

export function isAdviceQuery(question: string): boolean {
  return ADVICE_RE.test(question)
}

/** Reciprocal-rank fusion over ranked lists of keys; ties keep first-list order. */
export function rrfFuse<T>(lists: T[][], key: (t: T) => string, k = 60): T[] {
  const score = new Map<string, number>()
  const first = new Map<string, T>()
  const order = new Map<string, number>()
  let n = 0
  for (const list of lists) {
    list.forEach((item, rank) => {
      const id = key(item)
      score.set(id, (score.get(id) ?? 0) + 1 / (k + rank + 1))
      if (!first.has(id)) { first.set(id, item); order.set(id, n++) }
    })
  }
  return [...first.keys()]
    .sort((a, b) => (score.get(b)! - score.get(a)!) || (order.get(a)! - order.get(b)!))
    .map(id => first.get(id)!)
}

/** JSONL cache: one {key, value} per line; later lines win. */
export function loadJsonlCache<V>(file: string): Map<string, V> {
  const m = new Map<string, V>()
  if (!fs.existsSync(file)) return m
  for (const line of fs.readFileSync(file, 'utf8').split('\n')) {
    if (!line.trim()) continue
    try {
      const r = JSON.parse(line) as { key: string; value: V }
      if (typeof r.key === 'string') m.set(r.key, r.value)
    } catch { /* torn last line from an interrupted run */ }
  }
  return m
}

export function fileSha256(file: string): string {
  return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex')
}

export function promptSha256(prompt: string): string {
  return crypto.createHash('sha256').update(prompt).digest('hex')
}
