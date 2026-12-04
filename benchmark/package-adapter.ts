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
import { rrfFuse } from './user-facts.js'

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
  /** Extra queries (e.g. an LLM rewrite of the question) run on the same store;
   *  their rankings are fused with the main query's by reciprocal rank. */
  extraQueries?: string[]
  /** Profile recall: these units (extracted user facts) go into a second store
   *  that holds nothing else, are searched with every query, and fused in. */
  profileUnits?: Array<{ text: string; session: number }>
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

type Recalled = { id: string; statement?: string; source?: string }

function writeStore(store: StoreFns, dir: string, units: Array<{ text: string; session: number }>, questionId: string, idPrefix: string): void {
  const file = path.join(dir, 'engrams.yaml')
  store.saveEngrams(file, units.map((u, i) => ({
    id: `${idPrefix}-${i + 1}`,
    status: 'active',
    type: 'behavioral',
    scope: 'global',
    statement: u.text,
    source: sourceFor(questionId, u.session),
  })))
  const kept = store.loadEngrams(file).length
  if (kept !== units.length) {
    throw new Error(`the store kept ${kept} of ${units.length} saved units for ${questionId}; refusing to score it`)
  }
}

async function recallChecked(plur: PlurLike, query: string, input: PackageSearchInput): Promise<{ engrams: Recalled[]; remote: string | null }> {
  const res = await plur.recallHybridWithMeta(query, {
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
  return { engrams: res.engrams.slice(0, input.topK), remote: res.remote?.state ?? null }
}

export async function packageSearch(input: PackageSearchInput): Promise<PackageSearchResult> {
  const dirs: string[] = []
  const plurs: PlurLike[] = []
  const open = (units: Array<{ text: string; session: number }>, idPrefix: string): PlurLike => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'plur-bench-pkg-'))
    dirs.push(dir)
    writeStore(input.store, dir, units, input.questionId, idPrefix)
    const p = new input.Plur({ path: dir, autoDiscover: false })
    plurs.push(p)
    return p
  }
  try {
    const queries = [input.query, ...(input.extraQueries ?? []).filter(q => q && q !== input.query)]
    const lists: Array<Array<{ key: string; e: Recalled }>> = []
    let remoteState: string | null = null
    const run = async (p: PlurLike, q: string, tag: string) => {
      const r = await recallChecked(p, q, input)
      remoteState ??= r.remote
      lists.push(r.engrams.map(e => ({ key: `${tag}:${e.id}`, e })))
    }
    const main = open(input.units, 'ENG-PQ')
    for (const q of queries) {
      await run(main, q, 'm')
    }
    if (input.profileUnits && input.profileUnits.length > 0) {
      const prof = open(input.profileUnits, 'ENG-PF')
      for (const q of queries) {
        await run(prof, q, 'p')
      }
    }
    const ranked = lists.length === 1 ? lists[0] : rrfFuse(lists, x => x.key)
    const rankedSessions: number[] = []
    const statements: string[] = []
    for (const { e } of ranked.slice(0, input.topK)) {
      const s = sessionFromSource(e.source, input.questionId)
      if (s === null) {
        throw new Error(`cannot map recalled engram ${e.id} (source=${String(e.source)}) back to a session of ${input.questionId}`)
      }
      rankedSessions.push(s)
      statements.push((e.statement ?? '').trim())
    }
    return { rankedSessions, statements, remoteState }
  } finally {
    try {
      for (const p of plurs) await p.close?.()
    } finally {
      for (const d of dirs) fs.rmSync(d, { recursive: true, force: true })
    }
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
