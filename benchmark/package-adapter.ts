/**
 * Package-backed retrieval (--mode package).
 *
 * The other retrieval modes call a vendored copy of PLUR's search functions
 * (src/plur-core/), which drifts from what ships. This mode instead drives an
 * installed @plur-ai/core through its public API, one fresh store per question:
 * the haystack units are written with the package's own saveEngrams() (and read
 * back with loadEngrams() to prove none was dropped), then the question goes
 * through recallHybridWithMeta(). The recall ranking scored is exactly the one a
 * user's install returns for that release.
 *
 * Why saveEngrams and not learn/learnBatch: in 0.24.0, learnBatch on a fresh
 * store took ~17 s per unit and rising (each write re-embeds and rewrites the
 * embeddings cache), i.e. hours per question. This mode measures retrieval; the
 * write path is out of scope and recorded as `ingest: saveEngrams`.
 *
 * Refuses rather than scores a degraded or incomplete recall: a result missing
 * its semantic leg would silently measure keyword search and call it hybrid.
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

/** The slice of @plur-ai/core's Plur class this mode uses. */
export interface PlurLike {
  recallHybridWithMeta(query: string, options?: Record<string, unknown>): Promise<{
    engrams: Array<{ id: string; statement?: string; source?: string }>
    mode?: string
    degraded_reason?: string
    reranked?: number
    local_complete?: boolean
    remote?: { state?: string }
  }>
  close?(): Promise<void> | void
}

export type PlurCtor = new (options: { path?: string; autoDiscover?: boolean }) => PlurLike

/** The package's own store-file functions (exported by @plur-ai/core). */
export interface StoreFns {
  saveEngrams(filePath: string, engrams: Array<Record<string, unknown>>): void
  loadEngrams(filePath: string): unknown[]
}

export interface PackageSearchInput {
  Plur: PlurCtor
  store: StoreFns
  units: Array<{ text: string; session: number }>
  query: string
  topK: number
  rerank: boolean
  questionId: string
}

export interface PackageSearchResult {
  rankedSessions: number[]
  statements: string[]
  remoteState: string | null
}

/** Effectively no deadline: the benchmark measures ranking quality, not latency
 *  under a budget, and a deadline hit would truncate the semantic leg. */
const NO_DEADLINE_MS = 6 * 60 * 60 * 1000

const sourceFor = (questionId: string, session: number) => `pq:${questionId}:s${session}`

export function sessionFromSource(source: string | undefined, questionId: string): number | null {
  if (!source) return null
  const prefix = `pq:${questionId}:s`
  if (!source.startsWith(prefix)) return null
  const n = Number(source.slice(prefix.length))
  return Number.isInteger(n) && n > 0 ? n : null
}

export async function packageSearch(input: PackageSearchInput): Promise<PackageSearchResult> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'plur-bench-pkg-'))
  let plur: PlurLike | null = null
  try {
    const file = path.join(dir, 'engrams.yaml')
    input.store.saveEngrams(file, input.units.map((u, i) => ({
      id: `ENG-PQ-${i + 1}`,
      status: 'active',
      type: 'behavioral',
      scope: 'global',
      statement: u.text,
      source: sourceFor(input.questionId, u.session),
    })))
    const kept = input.store.loadEngrams(file).length
    if (kept !== input.units.length) {
      throw new Error(`the store kept ${kept} of ${input.units.length} saved units for ${input.questionId}; refusing to score it`)
    }
    plur = new input.Plur({ path: dir, autoDiscover: false })
    const res = await plur.recallHybridWithMeta(input.query, {
      limit: input.topK,
      rerank: input.rerank,
      deadline_ms: NO_DEADLINE_MS,
    })
    if (res.degraded_reason || (res.mode && res.mode !== 'hybrid')) {
      throw new Error(`package recall came back degraded (mode=${String(res.mode)}${res.degraded_reason ? `, ${res.degraded_reason}` : ''}) for ${input.questionId}; refusing to score it`)
    }
    if (input.rerank && !(typeof res.reranked === 'number' && res.reranked > 0)) {
      throw new Error(`rerank was requested but the result was not reranked (reranked=${String(res.reranked)}) for ${input.questionId}; the reranker fell back to fused order`)
    }
    if (res.local_complete === false) {
      throw new Error(`package recall reported an incomplete local result for ${input.questionId}; refusing to score it`)
    }
    const rankedSessions: number[] = []
    const statements: string[] = []
    for (const e of res.engrams.slice(0, input.topK)) {
      const s = sessionFromSource(e.source, input.questionId)
      if (s === null) {
        throw new Error(`cannot map recalled engram ${e.id} (source=${String(e.source)}) back to a session of ${input.questionId}`)
      }
      rankedSessions.push(s)
      statements.push((e.statement ?? '').trim())
    }
    return { rankedSessions, statements, remoteState: res.remote?.state ?? null }
  } finally {
    try { await plur?.close?.() } finally { fs.rmSync(dir, { recursive: true, force: true }) }
  }
}

/** Load Plur from an installed @plur-ai/core of a given version, laid out by
 *  scripts/install-plur-package.sh under vendor-pkg/<version>/. */
export async function loadPlurPackage(repoRoot: string, version: string): Promise<{ Plur: PlurCtor; store: StoreFns; version: string; entry: string }> {
  const pkgDir = path.join(repoRoot, 'vendor-pkg', version, 'node_modules', '@plur-ai', 'core')
  const pkgJson = path.join(pkgDir, 'package.json')
  if (!fs.existsSync(pkgJson)) {
    throw new Error(`@plur-ai/core ${version} is not installed at ${pkgDir}. Run: scripts/install-plur-package.sh ${version}`)
  }
  const meta = JSON.parse(fs.readFileSync(pkgJson, 'utf8')) as { version: string; main?: string; exports?: unknown }
  if (meta.version !== version) {
    throw new Error(`vendor-pkg/${version} holds @plur-ai/core ${meta.version}, not ${version}`)
  }
  const entry = path.join(pkgDir, meta.main ?? 'dist/index.js')
  const mod = await import(entry) as { Plur?: PlurCtor; saveEngrams?: StoreFns['saveEngrams']; loadEngrams?: StoreFns['loadEngrams'] }
  if (typeof mod.Plur !== 'function') throw new Error(`${entry} does not export Plur`)
  if (typeof mod.saveEngrams !== 'function' || typeof mod.loadEngrams !== 'function') {
    throw new Error(`${entry} does not export saveEngrams/loadEngrams`)
  }
  return { Plur: mod.Plur, store: { saveEngrams: mod.saveEngrams, loadEngrams: mod.loadEngrams }, version: meta.version, entry }
}
