/**
 * `enterprise-http` retrieval strategy — measures a LIVE PLUR Enterprise
 * deployment over its public REST API (`/api/v1/*`).
 *
 * Why this exists
 * ---------------
 * A server deployment does not necessarily run the same retrieval path as
 * vendored core. Every published plur-bench number therefore describes
 * *vendored core*, and says nothing about what a given deployment actually
 * serves. This strategy closes that gap: identical corpus, identical
 * questions, identical Recall@K scoring — whatever engine is behind the API.
 *
 * Protocol, per question
 * ----------------------
 *   prepare()  POST /api/v1/engrams   once per corpus unit (the ingest cost;
 *                                     deliberately OUTSIDE the timed window)
 *   search()   POST /api/v1/recall    one query          (the TIMED window)
 *   teardown() DELETE /api/v1/engrams/:id per ingested unit (retires them, so
 *                                     the next question starts from a clean
 *                                     recall surface)
 *
 * Id mapping
 * ----------
 * The server mints its own engram ids (`ENG-YYYY-MM-DD-NNN`), so the harness's
 * local `pq-N` ids never come back. `prepare()` records `serverId → local
 * engram` from each create response and `search()` maps recall hits back
 * through it. A hit whose id is not in the map is dropped: it is not part of
 * this question's corpus, so counting it would corrupt Recall@K.
 *
 * Auth / configuration (all via env, see `fromEnv()`):
 *   PLUR_ENTERPRISE_URL          base URL, e.g. https://plur.datafund.io
 *   PLUR_ENTERPRISE_TOKEN        bearer JWT or API key
 *   PLUR_ENTERPRISE_SCOPE        optional; defaults to the caller's personal
 *                                scope, resolved from GET /api/v1/me
 *   PLUR_ENTERPRISE_CONCURRENCY  optional; parallel ingest/retire requests (8)
 *   PLUR_ENTERPRISE_TIMEOUT_MS   optional; per-request timeout (30000)
 *
 * VERIFICATION STATUS: the request/response mapping is unit-tested against a
 * mocked fetch (`strategy-enterprise-http.test.ts`). It has NOT been run
 * against a live deployment from this repo.
 */
import type { Engram } from '../src/plur-core/schemas/engram.js'
import type { RetrievalStrategy, StrategyMode } from './retrieval-strategy.js'

/** Minimal shape of the `fetch` we depend on — injectable so tests can mock it
 *  without a network stack. */
export type FetchLike = (url: string, init?: {
  method?: string
  headers?: Record<string, string>
  body?: string
  signal?: AbortSignal
}) => Promise<{
  ok: boolean
  status: number
  text(): Promise<string>
}>

export interface EnterpriseHttpOptions {
  /** Base URL of the deployment, with or without a trailing slash. */
  baseUrl: string
  /** Bearer credential: a JWT from the OAuth flow or an API key from /me. */
  token: string
  /** Scope to ingest into and recall from. Default: the caller's personal
   *  scope (`user:<org_id>:<username>`), resolved lazily from GET /me. */
  scope?: string | null
  /** Parallel in-flight ingest / retire requests. */
  concurrency?: number
  /** Per-request timeout in ms. */
  timeoutMs?: number
  /** Injection seam for tests. Defaults to global fetch. */
  fetchImpl?: FetchLike
}

/** Thrown for any non-2xx response, carrying the status and a body excerpt so
 *  a failing run says WHY rather than "undefined is not an object". */
export class EnterpriseHttpError extends Error {
  constructor(readonly status: number, readonly method: string, readonly path: string, body: string) {
    super(`[enterprise-http] ${method} ${path} → HTTP ${status}: ${body.slice(0, 300)}`)
    this.name = 'EnterpriseHttpError'
  }
}

/** `GET /api/v1/me` response fields this strategy reads. */
interface MeResponse { username?: string; org_id?: string }
/** `POST /api/v1/engrams` response fields this strategy reads. */
interface CreateEngramResponse { id?: string; review_required?: boolean }
/** `POST /api/v1/recall` response fields this strategy reads. */
interface RecallResponse { results?: Array<{ id?: string }>; mode?: string; requested_mode?: string; vector?: boolean }

/**
 * Map a harness retrieval mode onto the enterprise recall API.
 *
 * The recall API exposes exactly two modes: `keyword` and `hybrid`. There is
 * NO cross-encoder rerank stage server-side, so `--mode rerank` has no honest
 * mapping: running it would measure hybrid while the manifest claimed rerank.
 * Rejecting it is the only non-misleading option.
 */
export function mapMode(mode: StrategyMode): 'keyword' | 'hybrid' {
  if (mode === 'bm25') return 'keyword'
  if (mode === 'hybrid') return 'hybrid'
  throw new Error(
    `[enterprise-http] --mode ${mode} is not available on PLUR Enterprise: its recall API exposes ` +
    `keyword|hybrid only (no cross-encoder rerank stage). Running it would silently measure hybrid ` +
    `under a 'rerank' label. Use --mode bm25 or --mode hybrid.`,
  )
}

/** Join a base URL and an absolute path without doubling or dropping slashes. */
export function joinUrl(baseUrl: string, path: string): string {
  return baseUrl.replace(/\/+$/, '') + path
}

/** Run `worker` over `items` with at most `limit` in flight, preserving nothing
 *  about order (callers key results by id, not position). */
async function mapWithConcurrency<T>(items: T[], limit: number, worker: (item: T, index: number) => Promise<void>): Promise<void> {
  const width = Math.max(1, Math.min(limit, items.length))
  let next = 0
  const runners = Array.from({ length: width }, async () => {
    for (;;) {
      const i = next++
      if (i >= items.length) return
      await worker(items[i], i)
    }
  })
  await Promise.all(runners)
}

export class EnterpriseHttpStrategy implements RetrievalStrategy {
  readonly name = 'enterprise-http'

  private readonly baseUrl: string
  private readonly token: string
  private readonly configuredScope: string | null
  private readonly concurrency: number
  private readonly timeoutMs: number
  private readonly fetchImpl: FetchLike

  /** Resolved once, then cached for the whole run. */
  private resolvedScope: string | null = null
  /** server engram id → the local corpus engram it was created from. */
  private serverToLocal = new Map<string, Engram>()
  /** Ingested server ids, in creation order — the teardown worklist. */
  private ingested: string[] = []

  constructor(opts: EnterpriseHttpOptions) {
    if (!opts.baseUrl?.trim()) throw new Error('[enterprise-http] baseUrl is required')
    if (!opts.token?.trim()) throw new Error('[enterprise-http] token is required')
    this.baseUrl = opts.baseUrl.trim()
    this.token = opts.token.trim()
    this.configuredScope = opts.scope?.trim() || null
    this.concurrency = Math.max(1, opts.concurrency ?? 8)
    this.timeoutMs = Math.max(1, opts.timeoutMs ?? 30_000)
    const impl = opts.fetchImpl ?? (globalThis.fetch as unknown as FetchLike | undefined)
    if (!impl) throw new Error('[enterprise-http] no fetch implementation available (Node >= 18 required)')
    this.fetchImpl = impl
  }

  /**
   * Build from the environment. Fails loudly on a missing URL or token rather
   * than silently producing a strategy that 401s on the first question.
   */
  static fromEnv(env: NodeJS.ProcessEnv = process.env): EnterpriseHttpStrategy {
    const baseUrl = env.PLUR_ENTERPRISE_URL?.trim()
    const token = env.PLUR_ENTERPRISE_TOKEN?.trim()
    if (!baseUrl || !token) {
      throw new Error(
        '[enterprise-http] --strategy enterprise-http needs PLUR_ENTERPRISE_URL and PLUR_ENTERPRISE_TOKEN. ' +
        'Point them at a deployment you are authorised to write to — the strategy ingests and then retires ' +
        "each question's corpus in the target scope.",
      )
    }
    const parsedConcurrency = parseInt(env.PLUR_ENTERPRISE_CONCURRENCY ?? '', 10)
    const parsedTimeout = parseInt(env.PLUR_ENTERPRISE_TIMEOUT_MS ?? '', 10)
    return new EnterpriseHttpStrategy({
      baseUrl,
      token,
      scope: env.PLUR_ENTERPRISE_SCOPE ?? null,
      concurrency: Number.isFinite(parsedConcurrency) && parsedConcurrency > 0 ? parsedConcurrency : undefined,
      timeoutMs: Number.isFinite(parsedTimeout) && parsedTimeout > 0 ? parsedTimeout : undefined,
    })
  }

  /** One authenticated JSON round-trip. Throws EnterpriseHttpError on non-2xx. */
  private async request<T>(method: 'GET' | 'POST' | 'DELETE', path: string, body?: unknown): Promise<T> {
    const controller = typeof AbortController === 'function' ? new AbortController() : null
    const timer = controller ? setTimeout(() => controller.abort(), this.timeoutMs) : null
    try {
      const res = await this.fetchImpl(joinUrl(this.baseUrl, path), {
        method,
        headers: {
          authorization: `Bearer ${this.token}`,
          accept: 'application/json',
          ...(body === undefined ? {} : { 'content-type': 'application/json' }),
        },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
        ...(controller ? { signal: controller.signal } : {}),
      })
      const text = await res.text()
      if (!res.ok) throw new EnterpriseHttpError(res.status, method, path, text)
      return (text ? JSON.parse(text) : {}) as T
    } finally {
      if (timer) clearTimeout(timer)
    }
  }

  /**
   * The scope this run ingests into and recalls from. An explicit
   * PLUR_ENTERPRISE_SCOPE wins; otherwise mirror the server's own default for
   * a write with no scope (`user:<org_id>:<username>`) so that recall can pass
   * an exact scope filter and never see another tenant's engrams.
   */
  async resolveScope(): Promise<string> {
    if (this.resolvedScope) return this.resolvedScope
    if (this.configuredScope) {
      this.resolvedScope = this.configuredScope
      return this.resolvedScope
    }
    const me = await this.request<MeResponse>('GET', '/api/v1/me')
    if (!me.username || !me.org_id) {
      throw new Error(
        `[enterprise-http] GET /api/v1/me did not return username + org_id (got ${JSON.stringify(me)}); ` +
        'set PLUR_ENTERPRISE_SCOPE explicitly.',
      )
    }
    this.resolvedScope = `user:${me.org_id}:${me.username}`
    return this.resolvedScope
  }

  /**
   * Ingest this question's corpus. Every unit becomes one engram in the target
   * scope; the server id it comes back with is what recall will return.
   *
   * Two failure modes are turned into hard errors rather than silent zero
   * recall:
   *   - `review_required: true` — the deployment's review policy parked the
   *     write as a draft, and the server excludes drafts from recall. The
   *     whole run would score 0% for a reason that has nothing to do with
   *     retrieval quality.
   *   - a create response with no `id` — nothing to map recall hits back to.
   */
  async prepare(engrams: Engram[]): Promise<void> {
    await this.teardown()
    const scope = await this.resolveScope()
    const collisions: string[] = []

    await mapWithConcurrency(engrams, this.concurrency, async (engram) => {
      const created = await this.request<CreateEngramResponse>('POST', '/api/v1/engrams', {
        statement: engram.statement,
        scope,
      })
      if (created.review_required) {
        throw new Error(
          `[enterprise-http] the deployment's review policy parked ingested engram ${created.id ?? '(no id)'} ` +
          `as a draft. Drafts are excluded from recall, so every question would score 0%. Ingest into a scope ` +
          'whose review policy is auto-approve, or approve the drafts before measuring.',
        )
      }
      if (!created.id) {
        throw new Error(`[enterprise-http] POST /api/v1/engrams returned no id: ${JSON.stringify(created)}`)
      }
      if (this.serverToLocal.has(created.id)) {
        // Server-side content-hash dedup collapsed two identical corpus units
        // into one engram. Keep the first mapping; the duplicate can then only
        // occupy one top-K slot instead of two.
        collisions.push(created.id)
        return
      }
      this.serverToLocal.set(created.id, engram)
      this.ingested.push(created.id)
    })

    if (collisions.length > 0) {
      console.warn(
        `[enterprise-http] ${collisions.length}/${engrams.length} corpus units deduped server-side ` +
        '(identical statements share a content hash); they occupy one recall slot, not several.',
      )
    }
  }

  /**
   * One recall round-trip, mapped back to local corpus engrams.
   *
   * The scope filter is passed explicitly so a shared deployment cannot leak
   * unrelated engrams into the measurement. Ids the harness does not recognise
   * are dropped — the honest outcome for a hit that is not in this question's
   * corpus.
   */
  async search(query: string, topK: number, mode: StrategyMode): Promise<Engram[]> {
    const scope = await this.resolveScope()
    const recalled = await this.request<RecallResponse>('POST', '/api/v1/recall', {
      query,
      mode: mapMode(mode),
      limit: topK,
      scope,
    })
    // A hybrid request that came back as keyword means the deployment has no
    // pgvector column — the run would be a BM25 run wearing a hybrid label.
    if (mode === 'hybrid' && recalled.mode === 'keyword') {
      throw new Error(
        '[enterprise-http] requested hybrid recall but the deployment answered with mode=keyword ' +
        '(pgvector unavailable). Measuring it would report a BM25 run as hybrid. Provision pgvector, ' +
        'or run --mode bm25.',
      )
    }
    const out: Engram[] = []
    for (const hit of recalled.results ?? []) {
      const local = hit.id ? this.serverToLocal.get(hit.id) : undefined
      if (local) out.push(local)
      if (out.length >= topK) break
    }
    return out
  }

  /**
   * Retire everything this instance ingested and forget the id map. Retiring
   * (rather than leaving the rows) matters because recall is scope-wide: a
   * leftover corpus from question N would pollute question N+1.
   *
   * Best-effort per id — one failed retire must not abort the sweep, or the
   * remaining rows stay live and corrupt every later question. Failures are
   * reported, never swallowed.
   */
  async teardown(): Promise<void> {
    const ids = this.ingested
    this.ingested = []
    this.serverToLocal = new Map()
    if (ids.length === 0) return
    const failures: string[] = []
    await mapWithConcurrency(ids, this.concurrency, async (id) => {
      try {
        await this.request('DELETE', `/api/v1/engrams/${encodeURIComponent(id)}`)
      } catch (err) {
        failures.push(`${id}: ${(err as Error).message}`)
      }
    })
    if (failures.length > 0) {
      console.warn(
        `[enterprise-http] failed to retire ${failures.length}/${ids.length} ingested engrams — they will ` +
        `pollute later questions in this scope:\n  ${failures.slice(0, 5).join('\n  ')}`,
      )
    }
  }
}
