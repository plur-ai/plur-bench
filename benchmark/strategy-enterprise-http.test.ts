/**
 * Request/response mapping tests for the `enterprise-http` strategy.
 * Run with: npm test
 *
 * NO LIVE SERVER IS CONTACTED. Every test drives a mocked `fetch` that records
 * the requests and replays canned responses shaped like PLUR Enterprise's
 * `/api/v1/*` surface (see enterprise `src/api/v1.ts`):
 *
 *   GET    /api/v1/me            → { username, email, org_id, role, scopes }
 *   POST   /api/v1/engrams       → 201 { ...engram, review_required }
 *   POST   /api/v1/recall        → { results, count, mode, requested_mode, vector }
 *   DELETE /api/v1/engrams/:id   → { id, status, scope }
 *
 * What this pins:
 *   - the routes, method, bearer header and JSON bodies actually sent
 *   - server ids → local corpus engrams (the server mints its own ids, so a
 *     wrong mapping would silently destroy Recall@K)
 *   - mode mapping (bm25→keyword, hybrid→hybrid, rerank→rejected)
 *   - the failure modes that would otherwise show up as a plausible-looking
 *     0% score: draft-parked ingest, hybrid silently degraded to keyword,
 *     recall hits from outside this question's corpus
 *   - teardown retires everything it ingested
 *
 * The live path itself is UNVERIFIED — see the note in the strategy header.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import type { Engram } from '../src/plur-core/schemas/engram.ts'
import {
  EnterpriseHttpStrategy,
  EnterpriseHttpError,
  joinUrl,
  mapMode,
  type FetchLike,
} from './strategy-enterprise-http.ts'

interface Recorded { method: string; url: string; headers: Record<string, string>; body: unknown }

/** Mock deployment: mints ENG-ids on create, answers recall from a supplied
 *  ranking function, and records every request for assertions. */
function mockServer(opts: {
  rank?: (statements: Array<{ id: string; statement: string }>, query: string) => string[]
  reviewRequired?: boolean
  recallMode?: string
  extraHits?: string[]
  meBody?: unknown
  failDeleteIds?: Set<string>
} = {}) {
  const requests: Recorded[] = []
  const store = new Map<string, string>()   // server id → statement
  const retired = new Set<string>()
  let seq = 0

  const fetchImpl: FetchLike = async (url, init) => {
    const method = init?.method ?? 'GET'
    const body = init?.body ? JSON.parse(init.body) : undefined
    requests.push({ method, url, headers: init?.headers ?? {}, body })
    const path = url.replace(/^https?:\/\/[^/]+/, '')
    const json = (status: number, payload: unknown) => ({
      ok: status >= 200 && status < 300,
      status,
      text: async () => JSON.stringify(payload),
    })

    if (method === 'GET' && path === '/api/v1/me') {
      return json(200, opts.meBody ?? { username: 'gregor', email: null, org_id: 'plur', role: 'admin', scopes: [] })
    }
    if (method === 'POST' && path === '/api/v1/engrams') {
      const id = `ENG-2026-07-26-${String(++seq).padStart(3, '0')}`
      store.set(id, String((body as { statement?: string }).statement ?? ''))
      return json(201, { id, statement: (body as { statement?: string }).statement, scope: (body as { scope?: string }).scope, review_required: opts.reviewRequired === true })
    }
    if (method === 'POST' && path === '/api/v1/recall') {
      const b = body as { query: string; limit: number }
      const live = [...store.entries()].filter(([id]) => !retired.has(id)).map(([id, statement]) => ({ id, statement }))
      const ranked = opts.rank ? opts.rank(live, b.query) : live.map(e => e.id)
      const hits = [...ranked, ...(opts.extraHits ?? [])].slice(0, b.limit)
      return json(200, {
        results: hits.map(id => ({ id, statement: store.get(id) ?? 'foreign' })),
        count: hits.length,
        mode: opts.recallMode ?? 'hybrid',
        requested_mode: (body as { mode?: string }).mode,
        vector: true,
      })
    }
    if (method === 'DELETE' && path.startsWith('/api/v1/engrams/')) {
      const id = decodeURIComponent(path.slice('/api/v1/engrams/'.length))
      if (opts.failDeleteIds?.has(id)) return json(500, { error: 'boom' })
      retired.add(id)
      return json(200, { id, status: 'retired', scope: 'user:plur:gregor' })
    }
    return json(404, { error: `unmocked ${method} ${path}` })
  }

  return { fetchImpl, requests, store, retired }
}

function engram(id: string, statement: string): Engram {
  return {
    id, version: 1, status: 'active', consolidated: false, type: 'behavioral',
    scope: 'global', visibility: 'private', statement, source: `test:${id}`,
    derivation_count: 0, pack: null, abstract: null, derived_from: null,
    knowledge_type: { memory_class: 'semantic', cognitive_level: 'apply' }, tags: [],
    activation: { retrieval_strength: 0.7, storage_strength: 1, frequency: 0, last_accessed: '2026-01-01' },
    associations: [], feedback_signals: { positive: 0, negative: 0, neutral: 0 },
  } as unknown as Engram
}

const CORPUS = [
  engram('pq-0', 'the deploy target is nightshift'),
  engram('pq-1', 'the server resolves permitted scopes'),
  engram('pq-2', 'lunch was risotto'),
]

const build = (fetchImpl: FetchLike, over: Partial<{ scope: string | null; concurrency: number }> = {}) =>
  new EnterpriseHttpStrategy({
    baseUrl: 'https://plur.example.test/',
    token: 'tok-abc',
    scope: over.scope ?? null,
    concurrency: over.concurrency ?? 1,   // serial keeps request order assertable
    fetchImpl,
  })

// --- pure helpers --------------------------------------------------------

test('mapMode: bm25→keyword, hybrid→hybrid, rerank rejected', () => {
  assert.equal(mapMode('bm25'), 'keyword')
  assert.equal(mapMode('hybrid'), 'hybrid')
  assert.throws(() => mapMode('rerank'), /no cross-encoder rerank stage/)
})

test('joinUrl never doubles or drops the separator', () => {
  assert.equal(joinUrl('https://h.test', '/api/v1/me'), 'https://h.test/api/v1/me')
  assert.equal(joinUrl('https://h.test/', '/api/v1/me'), 'https://h.test/api/v1/me')
  assert.equal(joinUrl('https://h.test///', '/api/v1/me'), 'https://h.test/api/v1/me')
})

test('constructor and fromEnv refuse an incomplete configuration', () => {
  const { fetchImpl } = mockServer()
  assert.throws(() => new EnterpriseHttpStrategy({ baseUrl: '', token: 't', fetchImpl }), /baseUrl is required/)
  assert.throws(() => new EnterpriseHttpStrategy({ baseUrl: 'https://h.test', token: '  ', fetchImpl }), /token is required/)
  assert.throws(() => EnterpriseHttpStrategy.fromEnv({} as NodeJS.ProcessEnv), /PLUR_ENTERPRISE_URL and PLUR_ENTERPRISE_TOKEN/)
  assert.throws(
    () => EnterpriseHttpStrategy.fromEnv({ PLUR_ENTERPRISE_URL: 'https://h.test' } as NodeJS.ProcessEnv),
    /PLUR_ENTERPRISE_URL and PLUR_ENTERPRISE_TOKEN/,
  )
  const s = EnterpriseHttpStrategy.fromEnv({
    PLUR_ENTERPRISE_URL: 'https://h.test',
    PLUR_ENTERPRISE_TOKEN: 'tok',
    PLUR_ENTERPRISE_SCOPE: 'group:plur/engineering',
  } as NodeJS.ProcessEnv)
  assert.equal(s.name, 'enterprise-http')
})

// --- scope resolution ----------------------------------------------------

test('scope defaults to the server-side personal scope resolved from /me', async () => {
  const srv = mockServer()
  const s = build(srv.fetchImpl)
  assert.equal(await s.resolveScope(), 'user:plur:gregor')
  // Cached — a second call must not issue another /me round-trip.
  assert.equal(await s.resolveScope(), 'user:plur:gregor')
  assert.equal(srv.requests.filter(r => r.url.endsWith('/api/v1/me')).length, 1)
})

test('an explicit scope wins and skips /me entirely', async () => {
  const srv = mockServer()
  const s = build(srv.fetchImpl, { scope: 'group:plur/engineering' })
  assert.equal(await s.resolveScope(), 'group:plur/engineering')
  assert.equal(srv.requests.length, 0)
})

test('a /me response without username+org_id is a hard error, not a guessed scope', async () => {
  const srv = mockServer({ meBody: { username: 'gregor' } })
  const s = build(srv.fetchImpl)
  await assert.rejects(() => s.resolveScope(), /set PLUR_ENTERPRISE_SCOPE explicitly/)
})

// --- ingest --------------------------------------------------------------

test('prepare POSTs one engram per corpus unit, authenticated, into the target scope', async () => {
  const srv = mockServer()
  const s = build(srv.fetchImpl)
  await s.prepare(CORPUS)

  const creates = srv.requests.filter(r => r.method === 'POST' && r.url.endsWith('/api/v1/engrams'))
  assert.equal(creates.length, 3)
  assert.deepEqual(creates.map(r => (r.body as { statement: string }).statement), CORPUS.map(e => e.statement))
  for (const c of creates) {
    assert.equal(c.url, 'https://plur.example.test/api/v1/engrams')
    assert.equal(c.headers.authorization, 'Bearer tok-abc')
    assert.equal(c.headers['content-type'], 'application/json')
    assert.equal((c.body as { scope: string }).scope, 'user:plur:gregor')
  }
})

test('prepare fails loudly when the review policy parks the ingest as a draft', async () => {
  // Drafts are excluded from recall server-side, so this would otherwise
  // report a flat 0% Recall@K that looks like a retrieval result.
  const srv = mockServer({ reviewRequired: true })
  const s = build(srv.fetchImpl)
  await assert.rejects(() => s.prepare(CORPUS), /parked ingested engram .* as a draft/)
})

test('a non-2xx response surfaces status + body rather than a null deref', async () => {
  const fetchImpl: FetchLike = async () => ({ ok: false, status: 401, text: async () => '{"error":"Unauthenticated"}' })
  const s = build(fetchImpl)
  await assert.rejects(() => s.prepare(CORPUS), (err: unknown) => {
    assert.ok(err instanceof EnterpriseHttpError)
    assert.equal(err.status, 401)
    assert.match(err.message, /GET \/api\/v1\/me → HTTP 401: \{"error":"Unauthenticated"\}/)
    return true
  })
})

test('prepare re-ingesting replaces the previous question corpus', async () => {
  const srv = mockServer()
  const s = build(srv.fetchImpl)
  await s.prepare(CORPUS)
  const firstIds = [...srv.store.keys()]
  await s.prepare([engram('pq-9', 'second question unit')])
  // prepare() tears the previous corpus down first, so nothing leaks forward.
  assert.deepEqual([...srv.retired].sort(), firstIds.sort())
})

// --- recall --------------------------------------------------------------

test('search maps server ids back to the local corpus engrams, best first', async () => {
  // Server ranks unit 2 (index 1) first, then unit 3, then unit 1.
  const srv = mockServer({ rank: (live) => [live[1].id, live[2].id, live[0].id] })
  const s = build(srv.fetchImpl)
  await s.prepare(CORPUS)
  const hits = await s.search('which scopes are permitted', 3, 'hybrid')
  assert.deepEqual(hits.map(e => e.id), ['pq-1', 'pq-2', 'pq-0'])
  // Identity, not a copy — the harness maps engram.id → session.
  assert.equal(hits[0], CORPUS[1])

  const recalls = srv.requests.filter(r => r.url.endsWith('/api/v1/recall'))
  assert.equal(recalls.length, 1)
  assert.deepEqual(recalls[0].body, {
    query: 'which scopes are permitted',
    mode: 'hybrid',
    limit: 3,
    scope: 'user:plur:gregor',
  })
  assert.equal(recalls[0].headers.authorization, 'Bearer tok-abc')
})

test('--mode bm25 asks for keyword recall', async () => {
  const srv = mockServer({ recallMode: 'keyword' })
  const s = build(srv.fetchImpl)
  await s.prepare(CORPUS)
  await s.search('risotto', 2, 'bm25')
  const recall = srv.requests.find(r => r.url.endsWith('/api/v1/recall'))!
  assert.equal((recall.body as { mode: string }).mode, 'keyword')
  assert.equal((recall.body as { limit: number }).limit, 2)
})

test('search truncates to topK and drops hits outside this question corpus', async () => {
  // A shared deployment could return an engram the harness never ingested;
  // counting it would corrupt Recall@K, since it maps to no session.
  const srv = mockServer({ extraHits: ['ENG-someone-elses-engram'] })
  const s = build(srv.fetchImpl)
  await s.prepare(CORPUS)
  const hits = await s.search('anything', 10, 'hybrid')
  assert.deepEqual(hits.map(e => e.id), ['pq-0', 'pq-1', 'pq-2'])
  const capped = await s.search('anything', 2, 'hybrid')
  assert.equal(capped.length, 2)
})

test('a hybrid request answered as keyword is rejected, not mislabelled', async () => {
  const srv = mockServer({ recallMode: 'keyword' })
  const s = build(srv.fetchImpl)
  await s.prepare(CORPUS)
  await assert.rejects(() => s.search('q', 5, 'hybrid'), /answered with mode=keyword/)
  // ...but a bm25 request answered as keyword is exactly right.
  assert.equal((await s.search('q', 5, 'bm25')).length, 3)
})

test('--mode rerank is refused before any request is made', async () => {
  const srv = mockServer()
  const s = build(srv.fetchImpl)
  await s.prepare(CORPUS)
  const before = srv.requests.length
  await assert.rejects(() => s.search('q', 5, 'rerank'), /no cross-encoder rerank stage/)
  assert.equal(srv.requests.length, before, 'a rejected mode must not hit the network')
})

// --- teardown ------------------------------------------------------------

test('teardown retires every ingested engram and is idempotent', async () => {
  const srv = mockServer()
  const s = build(srv.fetchImpl)
  await s.prepare(CORPUS)
  const ingested = [...srv.store.keys()]
  await s.teardown()
  assert.deepEqual([...srv.retired].sort(), ingested.sort())

  const deletes = srv.requests.filter(r => r.method === 'DELETE')
  assert.equal(deletes.length, 3)
  assert.deepEqual(deletes.map(r => r.url), ingested.map(id => `https://plur.example.test/api/v1/engrams/${id}`))

  const after = srv.requests.length
  await s.teardown()
  assert.equal(srv.requests.length, after, 'a second teardown must be a no-op')
})

test('teardown keeps sweeping after one retire fails, and says which', async () => {
  const srv = mockServer({ failDeleteIds: new Set(['ENG-2026-07-26-002']) })
  const s = build(srv.fetchImpl)
  await s.prepare(CORPUS)
  const warnings: string[] = []
  const realWarn = console.warn
  console.warn = (...args: unknown[]) => { warnings.push(args.map(String).join(' ')) }
  try { await s.teardown() } finally { console.warn = realWarn }
  // The other two still got retired — a mid-sweep abort would leave live rows
  // polluting every later question in the scope.
  assert.deepEqual([...srv.retired].sort(), ['ENG-2026-07-26-001', 'ENG-2026-07-26-003'])
  assert.equal(warnings.length, 1)
  assert.match(warnings[0], /failed to retire 1\/3 ingested engrams/)
  assert.match(warnings[0], /ENG-2026-07-26-002/)
})

test('search after teardown returns nothing rather than stale mappings', async () => {
  const srv = mockServer()
  const s = build(srv.fetchImpl)
  await s.prepare(CORPUS)
  await s.teardown()
  assert.deepEqual(await s.search('q', 5, 'hybrid'), [])
})

// --- concurrency --------------------------------------------------------

test('ingest honours the concurrency bound and still maps every unit', async () => {
  const srv = mockServer()
  let inFlight = 0
  let peak = 0
  const throttled: FetchLike = async (url, init) => {
    inFlight++
    peak = Math.max(peak, inFlight)
    try {
      await new Promise(r => setTimeout(r, 1))
      return await srv.fetchImpl(url, init)
    } finally { inFlight-- }
  }
  const many = Array.from({ length: 25 }, (_, i) => engram(`pq-${i}`, `unit number ${i}`))
  const s = build(throttled, { concurrency: 4 })
  await s.prepare(many)
  assert.equal(srv.store.size, 25)
  assert.ok(peak <= 4, `peak in-flight ${peak} exceeded the concurrency bound of 4`)
  assert.ok(peak > 1, 'requests were serialised — the concurrency pool did not engage')
  const hits = await s.search('unit', 25, 'hybrid')
  assert.equal(hits.length, 25)
  assert.equal(new Set(hits.map(e => e.id)).size, 25)
})
