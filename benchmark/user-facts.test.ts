/**
 * Tests for the preference work: user-fact extraction input, reply parsing, the
 * advice gate, rank fusion, and packageSearch with extra queries / a profile store.
 * Run with: npm test   (no network, no model)
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { userMessagesText, parseFacts, parseRewrite, isAdviceQuery, rrfFuse, loadJsonlCache } from './user-facts.js'
import { packageSearch, type PlurLike } from './package-adapter.js'

test('extraction input holds only the user messages, in order', () => {
  const text = userMessagesText([
    { role: 'user', content: 'I commute 40 minutes and love true crime podcasts.' },
    { role: 'assistant', content: 'SECRET assistant text' },
    { role: 'user', content: '  Any history shows?  ' },
    { role: 'user', content: '' },
  ])
  assert.equal(text, 'User: I commute 40 minutes and love true crime podcasts.\n\nUser: Any history shows?')
  assert.ok(!text.includes('SECRET'))
})

test('extraction input is capped', () => {
  assert.equal(userMessagesText([{ role: 'user', content: 'x'.repeat(100) }], 20).length, 20)
})

test('parseFacts keeps clean unique sentences and tolerates bad replies', () => {
  assert.deepEqual(parseFacts('{"facts": ["The user  likes tea.", "the user likes tea.", "", 3, "short"]}'), ['The user likes tea.'])
  assert.deepEqual(parseFacts('not json'), [])
  assert.deepEqual(parseFacts('{"facts": "nope"}'), [])
  assert.equal(parseFacts(JSON.stringify({ facts: Array.from({ length: 12 }, (_, i) => `The user fact number ${i}`) })).length, 8)
})

test('parseRewrite', () => {
  assert.equal(parseRewrite('{"query": " user podcasts  commute "}'), 'user podcasts commute')
  assert.equal(parseRewrite('{"query": ""}'), null)
  assert.equal(parseRewrite('oops'), null)
})

test('advice gate fires on recommendation questions, not on factual recall', () => {
  for (const q of [
    'Can you recommend some recent publications or conferences that I might find interesting?',
    'Can you suggest some activities I can do during my commute to work?',
    "I've been feeling nostalgic lately. Do you think it would be a good idea to attend my high school reunion?",
    'I was thinking of trying a new coffee creamer recipe. Any recommendations?',
    'What should I serve for dinner this weekend with my homegrown ingredients?',
  ]) assert.ok(isAdviceQuery(q), q)
  for (const q of [
    'How many days did I spend in Japan?',
    'What was the name of the restaurant I went to last Friday?',
    'When did I buy my new laptop?',
  ]) assert.ok(!isAdviceQuery(q), q)
})

test('rrfFuse rewards items ranked high in several lists, ties keep first-list order', () => {
  const fused = rrfFuse([['a', 'b', 'c'], ['c', 'b', 'd']], x => x)
  assert.deepEqual(fused.slice(0, 2).sort(), ['b', 'c'])
  assert.equal(fused[fused.length - 1], 'd')
  assert.deepEqual(rrfFuse([['a', 'b'], ['b', 'a']], x => x), ['a', 'b'])
})

test('loadJsonlCache skips a torn last line and lets later lines win', () => {
  const f = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'pbq-')), 'c.jsonl')
  fs.writeFileSync(f, '{"key":"a","value":1}\n{"key":"a","value":2}\n{"key":"b","val')
  const m = loadJsonlCache<number>(f)
  assert.equal(m.get('a'), 2)
  assert.equal(m.has('b'), false)
})

/** Stand-in Plur with STABLE ids (the index in its store) and a per-query ranking. */
function fakePlur(rank: (texts: string[], query: string) => number[], seen: { stores: string[][]; queries: string[] }) {
  const disk = new Map<string, Array<{ id: string; statement: string; source: string }>>()
  const store = {
    saveEngrams(file: string, engrams: any[]) { disk.set(file, engrams) },
    loadEngrams(file: string) { return disk.get(file) ?? [] },
  }
  class FakePlur implements PlurLike {
    private rows: Array<{ id: string; statement: string; source: string }>
    constructor(o: { path?: string }) {
      this.rows = disk.get(`${o.path}/engrams.yaml`)!
      seen.stores.push(this.rows.map(r => r.statement))
    }
    async recallHybridWithMeta(query: string, options?: Record<string, unknown>) {
      seen.queries.push(query)
      const order = rank(this.rows.map(r => r.statement), query)
      return {
        engrams: order.map(i => this.rows[i]),
        mode: 'hybrid',
        reranked: options?.rerank ? order.length : 0,
        local_complete: true,
        remote: { state: 'not_dialed' },
      }
    }
  }
  return { Plur: FakePlur, store }
}

test('packageSearch without extras makes one store and one query (unchanged baseline)', async () => {
  const seen = { stores: [] as string[][], queries: [] as string[] }
  const { Plur, store } = fakePlur(t => t.map((_, i) => i), seen)
  const r = await packageSearch({
    Plur, store, query: 'q', topK: 10, rerank: true, questionId: 'Q1',
    units: [{ text: 'a', session: 1 }, { text: 'b', session: 2 }],
  })
  assert.deepEqual(r.rankedSessions, [1, 2])
  assert.equal(seen.stores.length, 1)
  assert.deepEqual(seen.queries, ['q'])
})

test('packageSearch fuses a rewrite query and a facts-only profile store', async () => {
  const seen = { stores: [] as string[][], queries: [] as string[] }
  // Ranks whatever contains a word of the query first; otherwise store order.
  const rank = (texts: string[], query: string) => {
    const words = query.toLowerCase().split(/\W+/).filter(Boolean)
    const idx = texts.map((_, i) => i)
    return idx.sort((a, b) => Number(words.some(w => texts[b].toLowerCase().includes(w))) - Number(words.some(w => texts[a].toLowerCase().includes(w))))
  }
  const { Plur, store } = fakePlur(rank, seen)
  const r = await packageSearch({
    Plur, store, query: 'activities during my commute', topK: 3, rerank: false, questionId: 'Q2',
    extraQueries: ['user podcasts listening habits', 'activities during my commute'],
    units: [
      { text: 'user: what is a good laptop', session: 1 },
      { text: 'user: tips for a quiet commute', session: 2 },
      { text: 'user: I love true crime podcasts', session: 3 },
    ],
    profileUnits: [{ text: 'The user listens to podcasts on a 40-minute commute', session: 3 }],
  })
  // the duplicate extra query is dropped: 2 queries x 2 stores
  assert.deepEqual(seen.queries, ['activities during my commute', 'user podcasts listening habits', 'activities during my commute', 'user podcasts listening habits'])
  assert.equal(seen.stores.length, 2)
  assert.deepEqual(seen.stores[1], ['The user listens to podcasts on a 40-minute commute'])
  // session 3 is supported by the rewrite and by the profile store in both queries
  assert.equal(r.rankedSessions[0], 3)
  assert.equal(r.rankedSessions.length, 3)
})
