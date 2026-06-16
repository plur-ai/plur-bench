/**
 * PLUR adapter tests (#15): zero-score-drift vs the raw vendored-core primitive,
 * capabilities, and ingest/search/reset mechanics. bm25 path only — offline,
 * no embedder download (hybrid/rerank call the identical primitives).
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { PlurAdapter } from './plur.ts'
import type { AdapterSession } from './types.ts'
import { buildEngrams } from '../engrams.ts'
import { searchEngrams } from '../../src/plur-core/fts.ts'

const SESSIONS: AdapterSession[] = [
  { index: 1, turns: [{ role: 'user', content: 'My dog is a Labrador named Biscuit.' }] },
  { index: 2, turns: [{ role: 'user', content: 'The weather today is rainy and cold.' }] },
  { index: 3, turns: [{ role: 'user', content: 'I moved to Lisbon for a new job.' }] },
]
const QUERY = 'What breed is my dog?'

test('capabilities: PLUR is local, deterministic, role-aware, no bundled answer', () => {
  const a = new PlurAdapter({ mode: 'bm25', granularity: 'turn' })
  assert.equal(a.capabilities.local, true)
  assert.equal(a.capabilities.deterministic, true)
  assert.equal(a.capabilities.roles, true)
  assert.equal(a.capabilities.bundledAnswer, false)
  assert.equal(a.name, 'plur')
})

test('zero drift: adapter bm25 hits equal a direct searchEngrams call (same text, session, order)', async () => {
  // Reference: build engrams the shared way and call the primitive directly.
  const haystack_sessions = SESSIONS.map(s => s.turns)
  const { engrams, engramSession } = buildEngrams({ question_id: 'adapter', haystack_sessions }, 'turn')
  const idToSession = new Map(engrams.map((e, i) => [e.id, engramSession[i]]))
  const direct = searchEngrams(engrams, QUERY, 10)
  const directView = direct.map(e => ({ text: (e.statement ?? '').trim(), session: idToSession.get(e.id) }))

  // Adapter path.
  const a = new PlurAdapter({ mode: 'bm25', granularity: 'turn' })
  await a.ingest(SESSIONS)
  const { hits } = await a.search(QUERY, 10)
  const adapterView = hits.map(h => ({ text: h.text, session: h.session }))

  assert.deepEqual(adapterView, directView)
})

test('search returns hits tagged with the right session, ranked (top hit = the dog session)', async () => {
  const a = new PlurAdapter({ mode: 'bm25', granularity: 'turn' })
  await a.ingest(SESSIONS)
  const { hits } = await a.search(QUERY, 5)
  assert.ok(hits.length > 0)
  assert.equal(hits[0].session, 1) // the Labrador session
  // scores strictly decrease with rank
  for (let i = 1; i < hits.length; i++) assert.ok(hits[i].score < hits[i - 1].score)
})

test('reset clears state; ingest is idempotent per question', async () => {
  const a = new PlurAdapter({ mode: 'bm25', granularity: 'turn' })
  await a.ingest(SESSIONS)
  await a.reset()
  const { hits } = await a.search(QUERY, 5)
  assert.equal(hits.length, 0) // nothing ingested after reset
  await a.ingest(SESSIONS.slice(0, 1)) // only the dog session
  const again = await a.search(QUERY, 5)
  assert.ok(again.hits.every(h => h.session === 1))
})
