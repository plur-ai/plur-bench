#!/usr/bin/env npx tsx
/**
 * Matching ablation — what does core's substring rule actually buy?
 *
 * Core's BM25 matches a query token against a document token if EITHER contains
 * the other:
 *
 *     if (t.includes(qt) || qt.includes(t)) tf++
 *
 * There is no stemmer anywhere in the pipeline, so that rule is currently doing
 * the job stemming would normally do — it is what makes `deploying` match
 * `deploy`. That matters for Phase 4 of the convergence plan: pushing BM25 into
 * SQL means adopting the database's matching semantics, and Postgres `tsvector`
 * does stemmed *lexeme* matching with prefix support but no infix.
 *
 * So the question is not "substring vs proper search". It is which regime users
 * end up in:
 *
 *   substring — today. Morphology (crudely), prefix, and infix, in both
 *               directions.
 *   prefix    — bidirectional prefix. The closest available proxy for
 *               "Postgres tsvector with `:*` queries AND a real stemmer":
 *               forward covers `auth` -> `authorization`, and accepting a
 *               document token that is a prefix of the query token stands in
 *               for `deploying` -> `deploy`, which Postgres would do properly
 *               with Snowball. Treat its score as a LOWER bound on what
 *               Postgres would achieve.
 *   forward   — forward prefix only, i.e. literally `to_tsquery('auth:*')`
 *               with no stemmer. Isolates how much of the value is stemming
 *               rather than prefix matching.
 *   exact     — literal token equality. The naive "just drop substring" move.
 *
 * This measures the gap between them on a REAL engram corpus, rather than on
 * LongMemEval, because the product question is "what would a user stop finding",
 * and LongMemEval's per-question haystacks are not shaped like anyone's store.
 *
 * Read-only. Never writes to the corpus it is pointed at.
 *
 * Usage:
 *   npx tsx scripts/matching-ablation.ts [--corpus ~/.plur/engrams.yaml] [--top 5]
 */
import * as fs from 'fs'
import * as os from 'os'
import * as path from 'path'
import * as yaml from 'js-yaml'

// ---------------------------------------------------------------- tokenizing
// Lifted verbatim from core's fts.ts so the ablation measures core's rules,
// not an approximation of them.
const STOP_WORDS = new Set([
  'the', 'and', 'for', 'that', 'this', 'with', 'from', 'are', 'was',
  'were', 'been', 'have', 'has', 'not', 'but', 'its', 'you', 'your',
  'can', 'will', 'should', 'would', 'could', 'may', 'might',
])

function tokenize(text: string): string[] {
  return text.toLowerCase()
    .replace(/[^\w\s]/g, ' ')
    .split(/\s+/)
    .filter(w => w.length > 2)
    .filter(w => !STOP_WORDS.has(w))
}

type Mode = 'substring' | 'prefix' | 'forward' | 'exact'

/** Does document token `t` match query token `qt` under this regime? */
function matches(t: string, qt: string, mode: Mode): boolean {
  if (mode === 'exact') return t === qt
  // `forward` is exactly what Postgres `to_tsquery('auth:*')` expresses:
  // the query token is a prefix of the document token. One direction only.
  if (mode === 'forward') return t.startsWith(qt)
  if (mode === 'prefix') return t.startsWith(qt) || qt.startsWith(t)
  return t.includes(qt) || qt.includes(t)
}

/** True when a match exists under `substring` but not under `prefix` — i.e. the
 *  match is genuinely infix, the one class Postgres cannot express natively. */
function isInfixOnly(t: string, qt: string): boolean {
  return matches(t, qt, 'substring') && !matches(t, qt, 'prefix')
}

// ------------------------------------------------------------------- scoring
const K1 = 1.2
const B = 0.75

interface Doc { id: string; terms: string[]; text: string }

function score(doc: Doc, queryTokens: string[], idf: Map<string, number>, avgdl: number, mode: Mode): number {
  const docLen = doc.terms.length
  const hasNonZeroIdf = Array.from(idf.values()).some(v => v > 0)
  let s = 0
  for (const qt of queryTokens) {
    let w: number
    if (hasNonZeroIdf) {
      w = idf.get(qt) ?? 0
      if (w === 0) continue
    } else {
      w = 1
    }
    let tf = 0
    for (const t of doc.terms) if (matches(t, qt, mode)) tf++
    if (tf === 0) continue
    s += w * ((tf * (K1 + 1)) / (tf + K1 * (1 - B + B * docLen / avgdl)))
  }
  return s
}

function computeIdf(docs: Doc[], queryTokens: string[], mode: Mode): Map<string, number> {
  const N = docs.length
  const idf = new Map<string, number>()
  for (const qt of queryTokens) {
    let df = 0
    for (const d of docs) {
      if (d.terms.some(t => matches(t, qt, mode))) df++
    }
    idf.set(qt, Math.max(0, Math.log(N / (1 + df))))
  }
  return idf
}

function search(docs: Doc[], query: string, top: number, mode: Mode): string[] {
  const qt = tokenize(query)
  if (qt.length === 0) return []
  const idf = computeIdf(docs, qt, mode)
  const avgdl = docs.reduce((a, d) => a + d.terms.length, 0) / Math.max(1, docs.length)
  return docs
    .map(d => ({ id: d.id, s: score(d, qt, idf, avgdl, mode) }))
    .filter(r => r.s > 0)
    .sort((a, b) => b.s - a.s)
    .slice(0, top)
    .map(r => r.id)
}

// ---------------------------------------------------------------------- main
function arg(name: string, dflt: string): string {
  const i = process.argv.indexOf(name)
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : dflt
}

const corpusPath = arg('--corpus', path.join(os.homedir(), '.plur', 'engrams.yaml'))
const TOP = Number(arg('--top', '5'))

const raw = yaml.load(fs.readFileSync(corpusPath, 'utf8')) as any
const engrams: any[] = Array.isArray(raw) ? raw : (raw?.engrams ?? [])
if (engrams.length === 0) {
  console.error(`no engrams found in ${corpusPath}`)
  process.exit(1)
}

// Same field set core searches over (statement + domain + tags + rationale).
const docs: Doc[] = engrams
  .filter(e => (e?.status ?? 'active') === 'active')
  .map(e => {
    const parts = [e.statement ?? '']
    if (e.domain) parts.push(String(e.domain).replace(/\./g, ' '))
    if (Array.isArray(e.tags)) parts.push(e.tags.join(' '))
    if (e.rationale) parts.push(e.rationale)
    const text = parts.join(' ')
    return { id: e.id ?? '?', text, terms: tokenize(text) }
  })

/**
 * Queries: partial words are the interesting case, because that is exactly what
 * substring matching buys and what users actually type. Sampling whole tokens
 * out of the corpus would bias every regime toward agreement and prove nothing.
 */
const QUERIES = [
  'auth', 'authoriz', 'deploy', 'deploying', 'deployment',
  'postgres', 'postgresql', 'vector', 'embedding', 'embeddings',
  'scope', 'scopes', 'scoping', 'recall', 'recalls',
  'index', 'indexing', 'migrat', 'migration', 'migrations',
  'benchmark', 'benchmarking', 'concurren', 'concurrency',
  'test', 'testing', 'config', 'configuration', 'token', 'tokens',
  'session', 'sessions', 'engram', 'engrams', 'search', 'searching',
]

console.log(`corpus: ${corpusPath}`)
console.log(`active engrams: ${docs.length}   queries: ${QUERIES.length}   top-K: ${TOP}\n`)

let zeroSub = 0, zeroPre = 0, zeroFwd = 0, zeroExa = 0
let lostVsExact = 0, lostVsPrefix = 0, lostVsFwd = 0
const overlapPre: number[] = []
const overlapFwd: number[] = []
const overlapExa: number[] = []
const infixExamples: string[] = []

for (const q of QUERIES) {
  const sub = search(docs, q, TOP, 'substring')
  const pre = search(docs, q, TOP, 'prefix')
  const fwd = search(docs, q, TOP, 'forward')
  const exa = search(docs, q, TOP, 'exact')

  if (sub.length === 0) zeroSub++
  if (pre.length === 0) zeroPre++
  if (fwd.length === 0) zeroFwd++
  if (exa.length === 0) zeroExa++

  // "it forgot": substring finds something, the other regime finds nothing.
  if (sub.length > 0 && exa.length === 0) lostVsExact++
  if (sub.length > 0 && pre.length === 0) lostVsPrefix++
  if (sub.length > 0 && fwd.length === 0) lostVsFwd++

  const jac = (a: string[], b: string[]) => {
    if (a.length === 0 && b.length === 0) return 1
    const A = new Set(a), Bs = new Set(b)
    const inter = [...A].filter(x => Bs.has(x)).length
    return inter / (new Set([...a, ...b]).size || 1)
  }
  overlapPre.push(jac(sub, pre))
  overlapFwd.push(jac(sub, fwd))
  overlapExa.push(jac(sub, exa))

  // Collect a couple of genuinely-infix matches to show what is at stake.
  if (infixExamples.length < 6) {
    const qts = tokenize(q)
    outer: for (const d of docs) {
      for (const t of d.terms) {
        for (const qt of qts) {
          if (isInfixOnly(t, qt)) { infixExamples.push(`"${q}" → token "${t}"`); break outer }
        }
      }
    }
  }
}

const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / (a.length || 1)
const pct = (n: number) => `${((n / QUERIES.length) * 100).toFixed(0)}%`

console.log('QUERIES RETURNING NOTHING')
console.log(`  substring (today) : ${zeroSub}/${QUERIES.length}  ${pct(zeroSub)}`)
console.log(`  prefix  bidirectional: ${zeroPre}/${QUERIES.length}  ${pct(zeroPre)}`)
console.log(`  forward (Postgres :*) : ${zeroFwd}/${QUERIES.length}  ${pct(zeroFwd)}`)
console.log(`  exact   (naive)   : ${zeroExa}/${QUERIES.length}  ${pct(zeroExa)}`)
console.log()
console.log('"IT FORGOT" — substring finds results, the alternative finds none')
console.log(`  vs prefix bidirectional: ${lostVsPrefix}/${QUERIES.length}  ${pct(lostVsPrefix)}`)
console.log(`  vs forward (Postgres)  : ${lostVsFwd}/${QUERIES.length}  ${pct(lostVsFwd)}`)
console.log(`  vs exact  : ${lostVsExact}/${QUERIES.length}  ${pct(lostVsExact)}`)
console.log()
console.log(`TOP-${TOP} OVERLAP WITH TODAY (mean Jaccard)`)
console.log(`  prefix bidirectional : ${mean(overlapPre).toFixed(3)}`)
console.log(`  forward (Postgres :*): ${mean(overlapFwd).toFixed(3)}`)
console.log(`  exact  : ${mean(overlapExa).toFixed(3)}`)
console.log()
if (infixExamples.length) {
  console.log('INFIX-ONLY MATCHES (lost under Postgres tsvector, kept by pg_trgm)')
  for (const e of infixExamples) console.log(`  ${e}`)
}
