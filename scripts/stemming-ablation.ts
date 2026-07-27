#!/usr/bin/env npx tsx
/**
 * Stemming ablation — the measurement `matching-ablation.ts` was missing.
 *
 * That script compared core's substring rule against exact matching and against
 * a bidirectional-prefix *proxy* for Postgres. The proxy was the weak link: the
 * real alternative is `tsvector` with Snowball stemming, and prefix-matching is
 * a poor stand-in for a stemmer. `deploying` -> `deploy` is a prefix relation;
 * `ran` -> `run`, `queries` -> `queri`, `indices` -> `indic` are not.
 *
 * So the earlier conclusion — "0.681 overlap, treat as a lower bound" — rested
 * on an approximation of exactly the thing under debate. This measures the real
 * thing, by asking a live Postgres for the actual lexemes.
 *
 * Both arms use the identical BM25 implementation (same k1, b, same IDF, same
 * length normalisation). The ONLY difference is how a query term is matched to
 * a document term:
 *
 *   substring : core today — t.includes(qt) || qt.includes(t), over raw tokens
 *   stemmed   : Snowball lexeme equality, plus `:*` prefix, over to_tsvector output
 *
 * Requires Postgres. Read-only with respect to the engram corpus.
 *
 * Usage:
 *   PGURL=postgres://user:pass@127.0.0.1:5432/db npx tsx scripts/stemming-ablation.ts
 */
import * as fs from 'fs'
import * as os from 'os'
import * as path from 'path'
import * as yaml from 'js-yaml'
import pg from 'pg'

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'that', 'this', 'with', 'from', 'are', 'was',
  'were', 'been', 'have', 'has', 'not', 'but', 'its', 'you', 'your',
  'can', 'will', 'should', 'would', 'could', 'may', 'might',
])

/** core's tokenizer, verbatim */
function tokenize(text: string): string[] {
  return text.toLowerCase()
    .replace(/[^\w\s]/g, ' ')
    .split(/\s+/)
    .filter(w => w.length > 2)
    .filter(w => !STOP_WORDS.has(w))
}

const K1 = 1.2
const B = 0.75

interface Doc { id: string; raw: string[]; lex: string[] }

type Arm = 'substring' | 'stemmed'

/**
 * A stemmed query carries TWO forms, and conflating them is a real bug.
 *
 * For a whole word, the query stems the same way the document did, and lexeme
 * equality is the match: `queries` -> `queri` on both sides.
 *
 * For a PARTIAL word — `authoriz`, `migrat`, `concurren` — stemming is
 * meaningless, because the fragment is not a word. Snowball returns the
 * fragment roughly unchanged, and it will never equal the document's lexeme
 * (`author`). Postgres does not do that either: a search UI issues
 * `to_tsquery('authoriz:*')`, a PREFIX query on the RAW fragment, matched
 * against the document's lexemes. Stemming the fragment first and then
 * demanding equality tests something nobody would ever run.
 *
 * So `stemmed` carries both: the stemmed form for equality, and the raw form
 * for the `:*` prefix.
 */
interface QueryTerm { stem: string; raw: string }

function matchesSub(t: string, qt: string): boolean {
  return t.includes(qt) || qt.includes(t)
}

function matchesStem(lexeme: string, q: QueryTerm): boolean {
  return lexeme === q.stem || lexeme.startsWith(q.raw)
}

function terms(d: Doc, arm: Arm): string[] {
  return arm === 'substring' ? d.raw : d.lex
}

function search(docs: Doc[], q: string[] | QueryTerm[], top: number, arm: Arm): string[] {
  if (q.length === 0) return []
  const N = docs.length
  const hit = (t: string, i: number) => arm === 'substring'
    ? matchesSub(t, q[i] as string)
    : matchesStem(t, q[i] as QueryTerm)

  const idf: number[] = []
  for (let i = 0; i < q.length; i++) {
    let df = 0
    for (const d of docs) if (terms(d, arm).some(t => hit(t, i))) df++
    idf.push(Math.max(0, Math.log(N / (1 + df))))
  }
  const avgdl = docs.reduce((a, d) => a + terms(d, arm).length, 0) / Math.max(1, N)
  const hasNonZero = idf.some(v => v > 0)

  return docs
    .map(d => {
      const ts = terms(d, arm)
      let s = 0
      for (let i = 0; i < q.length; i++) {
        const w = hasNonZero ? idf[i] : 1
        if (hasNonZero && w === 0) continue
        let tf = 0
        for (const t of ts) if (hit(t, i)) tf++
        if (tf === 0) continue
        s += w * ((tf * (K1 + 1)) / (tf + K1 * (1 - B + B * ts.length / avgdl)))
      }
      return { id: d.id, s }
    })
    .filter(r => r.s > 0)
    .sort((a, b) => b.s - a.s)
    .slice(0, top)
    .map(r => r.id)
}

const QUERIES = [
  'auth', 'authoriz', 'deploy', 'deploying', 'deployment',
  'postgres', 'postgresql', 'vector', 'embedding', 'embeddings',
  'scope', 'scopes', 'scoping', 'recall', 'recalls',
  'index', 'indexing', 'indices', 'migrat', 'migration', 'migrations',
  'benchmark', 'benchmarking', 'concurren', 'concurrency',
  'test', 'testing', 'config', 'configuration', 'token', 'tokens',
  'session', 'sessions', 'engram', 'engrams', 'search', 'searching',
  'query', 'queries', 'run', 'running', 'ran',
]

async function main() {
  const url = process.env.PGURL
  if (!url) { console.error('PGURL is required'); process.exit(1) }
  const corpusPath = process.env.CORPUS ?? path.join(os.homedir(), '.plur', 'engrams.yaml')
  const TOP = Number(process.env.TOP ?? '5')

  const raw = yaml.load(fs.readFileSync(corpusPath, 'utf8')) as any
  const engrams: any[] = Array.isArray(raw) ? raw : (raw?.engrams ?? [])

  const texts: { id: string; text: string }[] = engrams
    .filter(e => (e?.status ?? 'active') === 'active')
    .map(e => {
      const parts = [e.statement ?? '']
      if (e.domain) parts.push(String(e.domain).replace(/\./g, ' '))
      if (Array.isArray(e.tags)) parts.push(e.tags.join(' '))
      if (e.rationale) parts.push(e.rationale)
      return { id: e.id ?? '?', text: parts.join(' ') }
    })

  const pool = new pg.Pool({ connectionString: url })

  // Ask Postgres for the real Snowball lexemes, in batches.
  const docs: Doc[] = []
  const BATCH = 200
  for (let i = 0; i < texts.length; i += BATCH) {
    const slice = texts.slice(i, i + BATCH)
    const { rows } = await pool.query<{ i: number; lex: string[] }>(
      `SELECT ord - 1 AS i,
              ARRAY(SELECT lexeme FROM unnest(to_tsvector('english', t)) AS lexeme) AS lex
         FROM unnest($1::text[]) WITH ORDINALITY AS u(t, ord)`,
      [slice.map(s => s.text)],
    )
    for (const r of rows) {
      const src = slice[r.i]
      docs.push({ id: src.id, raw: tokenize(src.text), lex: (r.lex ?? []).filter(l => l.length > 2) })
    }
  }

  // Stem the queries the same way.
  const { rows: qrows } = await pool.query<{ i: number; lex: string[] }>(
    `SELECT ord - 1 AS i,
            ARRAY(SELECT lexeme FROM unnest(to_tsvector('english', t)) AS lexeme) AS lex
       FROM unnest($1::text[]) WITH ORDINALITY AS u(t, ord)`,
    [QUERIES],
  )
  const qLex = new Map<number, string[]>()
  for (const r of qrows) qLex.set(r.i, r.lex ?? [])

  await pool.end()

  console.log(`corpus: ${corpusPath}`)
  console.log(`active engrams: ${docs.length}   queries: ${QUERIES.length}   top-K: ${TOP}\n`)

  let zeroSub = 0, zeroStem = 0, lost = 0, gained = 0
  const overlap: number[] = []
  const movers: string[] = []

  for (let i = 0; i < QUERIES.length; i++) {
    const q = QUERIES[i]
    const rawToks = tokenize(q)
    const sub = search(docs, rawToks, TOP, 'substring')
    // Pair each raw token with its Snowball lexeme. When the fragment is not a
    // word the lexeme is useless, but the raw form still drives the `:*` prefix.
    const ql = (qLex.get(i) ?? []).filter(l => l.length > 2)
    const qTerms: QueryTerm[] = rawToks.map((r, k) => ({ raw: r, stem: ql[k] ?? r }))
    const stem = search(docs, qTerms, TOP, 'stemmed')

    if (sub.length === 0) zeroSub++
    if (stem.length === 0) zeroStem++
    if (sub.length > 0 && stem.length === 0) lost++
    if (sub.length === 0 && stem.length > 0) gained++

    const A = new Set(sub), Bs = new Set(stem)
    const inter = [...A].filter(x => Bs.has(x)).length
    const j = (sub.length === 0 && stem.length === 0) ? 1 : inter / (new Set([...sub, ...stem]).size || 1)
    overlap.push(j)
    if (j < 0.34 && movers.length < 8) movers.push(`${q} (overlap ${j.toFixed(2)})`)
  }

  const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / (a.length || 1)
  const pct = (n: number) => `${((n / QUERIES.length) * 100).toFixed(0)}%`

  console.log('RETURNS NOTHING')
  console.log(`  substring (today)      : ${zeroSub}/${QUERIES.length}  ${pct(zeroSub)}`)
  console.log(`  stemmed (real Snowball): ${zeroStem}/${QUERIES.length}  ${pct(zeroStem)}`)
  console.log()
  console.log('"IT FORGOT" / "IT FOUND MORE"')
  console.log(`  substring finds, stemmed does not : ${lost}/${QUERIES.length}  ${pct(lost)}`)
  console.log(`  stemmed finds, substring does not : ${gained}/${QUERIES.length}  ${pct(gained)}`)
  console.log()
  console.log(`TOP-${TOP} OVERLAP (mean Jaccard, stemmed vs today): ${mean(overlap).toFixed(3)}`)
  console.log(`  (matching-ablation's bidirectional-prefix PROXY scored 0.681)`)
  if (movers.length) {
    console.log('\nQUERIES THAT MOVE MOST')
    for (const m of movers) console.log(`  ${m}`)
  }
}

main().catch(e => { console.error(e); process.exit(1) })
