#!/usr/bin/env npx tsx
/**
 * Per-question protocol benchmark for LongMemEval-S.
 *
 * The canonical methodology used by gbrain, mem0, Letta, and the
 * LongMemEval paper. Each question gets its own corpus; scoring uses
 * LongMemEval's canonical `answer_session_ids` (strict R@K).
 *
 * Uses PLUR's vendored production retrieval code (`searchEngrams`,
 * `hybridSearchWithMeta`, `applyReranker`) so the numbers match what
 * PLUR ships.
 *
 * Resume / checkpoint:
 *   --checkpoint-dir <path>   each question writes a JSON; restart skips done.
 *   Survives sleep, kill, crash.
 *
 * Usage:
 *   npx tsx benchmark/per-question.ts --mode bm25 --corpus corpus/longmemeval-s.json
 *   npx tsx benchmark/per-question.ts --mode hybrid --checkpoint-dir results/hybrid-checkpoints
 *   npx tsx benchmark/per-question.ts --mode rerank --limit 50  --checkpoint-dir results/rerank-checkpoints
 *
 * Resume next batch after stopping at 50:
 *   npx tsx benchmark/per-question.ts --mode rerank --limit 100 --checkpoint-dir results/rerank-checkpoints
 *   (limit 100 = scans first 100 questions; checkpoints from previous 50 skip)
 */
import * as fs from 'fs'
import * as os from 'os'
import * as path from 'path'
import { fileURLToPath, pathToFileURL } from 'url'
import { searchEngrams, engramSearchText } from '../src/plur-core/fts.js'
import { rrfMerge, applyReranker } from '../src/plur-core/hybrid-search.js'
import { getReranker, resolveRerankerName } from '../src/plur-core/rerankers/index.js'
import { getEmbedder, resolveEmbedderName } from '../src/plur-core/embedders/index.js'
import { packageSearch, loadPlurPackage } from './package-adapter.js'
import { loadJsonlCache, fileSha256, promptSha256, FACTS_PROMPT, REWRITE_PROMPT, isAdviceQuery } from './user-facts.js'
import type { Engram } from '../src/plur-core/schemas/engram.js'
import { chunkText } from './chunker.js'
import { sha256OfFile, loadDatasets } from './corpus.js'
import type { DatasetMeta } from './corpus.js'
import {
  buildMethodology,
  methodologyHash,
  collectEnvironment,
  validateManifest,
  type CategoryStat,
} from './methodology.js'
import {
  resolveJudgeName,
  resolveJudgeModel,
  resolveAnswerModel,
  getJudge,
  getAnswerGenerator,
  type Judge,
  type AnswerGenerator,
} from '../src/plur-core/judges/index.js'
import { loadJudgePrompt, renderJudgePrompt, judgeQuestion, aggregateRuns } from './judge-scoring.js'
import { parseLocomo } from './locomo.js'

/**
 * How each conversation is sliced into search units. This is the lever that
 * makes our numbers comparable (or not) to gbrain's:
 *   - 'turn'    : one unit per conversation message (PLUR's original default).
 *   - 'chunk'   : one page per session, sliced into 300-word chunks — MATCHES
 *                 gbrain. Use this for any gbrain comparison.
 *   - 'session' : one unit per whole session (coarsest; note it truncates at
 *                 the embedder's context limit, so it is only a clean control
 *                 for the keyword/BM25 mode, not the vector modes).
 */
export type Granularity = 'turn' | 'chunk' | 'session'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)
const DEFAULT_CORPUS = path.join(__dirname, '../corpus/longmemeval_s.json')

function cosineSim(a: Float32Array, b: Float32Array): number {
  let dot = 0, na = 0, nb = 0
  const n = Math.min(a.length, b.length)
  for (let i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12)
}

const CACHE_ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'plur-bench-pq-cache-'))
process.on('exit', () => {
  try { fs.rmSync(CACHE_ROOT, { recursive: true, force: true }) } catch { /* ignore */ }
})

export interface LMEvalQuestion {
  question_id: string
  question_type: string
  question: string
  answer: string | number
  haystack_session_ids: string[]
  haystack_sessions: Array<Array<{ role?: string; content?: string }>>
  answer_session_ids: string[]
}

type RetrievalMode = 'bm25' | 'hybrid' | 'rerank' | 'package'
type ControlMode = 'full-context' | 'no-memory'
type Mode = RetrievalMode | ControlMode
const MODES: Mode[] = ['bm25', 'hybrid', 'rerank', 'package', 'full-context', 'no-memory']
/** True for the no-retrieval control baselines (full-context / no-memory). #11 */
export const isControlMode = (m: string): m is ControlMode => m === 'full-context' || m === 'no-memory'

interface RunOptions {
  mode: Mode
  granularity: Granularity
  corpusPath: string
  limit?: number
  topK: number
  checkpointDir?: string
  // When true, collapse the ranked results to the highest-ranked unit per
  // session before scoring, so the top-K always represents K *distinct*
  // sessions — matching gbrain's best-per-page CTE. Default off so existing
  // checkpointed runs stay reproducible. Only meaningful at chunk/turn
  // granularity (a no-op at session granularity, where units are already
  // one-per-session). See issue #6.
  dedupSessions: boolean
  // Scoring mode. 'canonical_doc' (default) = retrieval R@K, free, no network.
  // 'llm_judge' = generate an answer from the top-K context and have a judge
  // model rule it correct/incorrect, reported as accuracy ± SD over --runs. #10
  scoring: 'canonical_doc' | 'llm_judge'
  // Number of gen+judge passes for llm_judge accuracy ± SD (paper-parity 10).
  runs: number
  // Corpus file format / parser. 'locomo' converts LOCOMO → per-question. #12
  format: 'longmemeval' | 'locomo'
  // Protocol preset bundling comparability-critical choices. #12
  preset?: 'mem0-paper'
  // Judge/answer model pins from a preset (env still wins). #12
  judgeModel?: string
  answerModel?: string
  // Published-numbers registry id this run is comparable to. #12
  comparabilityTarget: string | null
  // Drop LOCOMO category-5 (adversarial) QAs — mem0's protocol. #12
  excludeAdversarial: boolean
  // --mode package: the installed @plur-ai/core release to drive (vendor-pkg/<v>)
  plurVersion?: string
  // --mode package: ask the package to rerank (rerank: true) instead of its default
  packageRerank: boolean
  // --mode package, preference work: extracted user facts (scripts/extract-user-facts.ts)
  userFactsPath?: string
  // --mode package: for advice-shaped questions, also search a facts-only store and fuse
  profileRecall: boolean
  // --mode package: LLM rewrite of each question, searched alongside it and fused
  queryRewritePath?: string
  // Only run questions of this question_type (e.g. single-session-preference)
  questionType?: string
}

/** mem0-paper preset (arXiv:2504.19413): pins the comparability-critical choices.
 *  Applied only to options the caller did not set explicitly. */
function applyPreset(opts: RunOptions, seen: Set<string>): void {
  if (opts.preset !== 'mem0-paper') return
  if (!seen.has('--scoring')) opts.scoring = 'llm_judge'
  if (!seen.has('--runs')) opts.runs = 10
  if (!seen.has('--top-k')) opts.topK = 30
  opts.judgeModel = opts.judgeModel ?? 'gpt-4o-mini'
  opts.answerModel = opts.answerModel ?? 'gpt-4o-mini'
  opts.comparabilityTarget = opts.comparabilityTarget ?? 'mem0-paper-locomo'
  // category-5 exclusion is on by default; the preset makes the intent explicit.
  opts.excludeAdversarial = true
}

function parseArgs(argv: string[]): RunOptions {
  // Default granularity is 'turn' to keep existing runs reproducible.
  // Pass --granularity chunk for a fair gbrain comparison.
  const opts: RunOptions = { mode: 'bm25', granularity: 'turn', topK: 10, corpusPath: DEFAULT_CORPUS, dedupSessions: false, scoring: 'canonical_doc', runs: 3, format: 'longmemeval', comparabilityTarget: null, excludeAdversarial: true, packageRerank: false, profileRecall: false }
  const seen = new Set<string>()
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    seen.add(a)
    if (a === '--mode' && argv[i + 1]) opts.mode = argv[++i] as RunOptions['mode']
    else if (a === '--granularity' && argv[i + 1]) opts.granularity = argv[++i] as Granularity
    else if (a === '--corpus' && argv[i + 1]) opts.corpusPath = argv[++i]
    else if (a === '--limit' && argv[i + 1]) opts.limit = parseInt(argv[++i], 10)
    else if (a === '--top-k' && argv[i + 1]) opts.topK = parseInt(argv[++i], 10)
    else if (a === '--checkpoint-dir' && argv[i + 1]) opts.checkpointDir = argv[++i]
    else if (a === '--dedup-sessions') opts.dedupSessions = true
    else if (a === '--scoring' && argv[i + 1]) opts.scoring = argv[++i] as RunOptions['scoring']
    else if (a === '--runs' && argv[i + 1]) opts.runs = parseInt(argv[++i], 10)
    else if (a === '--format' && argv[i + 1]) opts.format = argv[++i] as RunOptions['format']
    else if (a === '--preset' && argv[i + 1]) opts.preset = argv[++i] as RunOptions['preset']
    else if (a === '--include-adversarial') opts.excludeAdversarial = false
    else if (a === '--plur-version' && argv[i + 1]) opts.plurVersion = argv[++i]
    else if (a === '--package-rerank') opts.packageRerank = true
    else if (a === '--user-facts' && argv[i + 1]) opts.userFactsPath = argv[++i]
    else if (a === '--profile-recall') opts.profileRecall = true
    else if (a === '--query-rewrite' && argv[i + 1]) opts.queryRewritePath = argv[++i]
    else if (a === '--question-type' && argv[i + 1]) opts.questionType = argv[++i]
  }
  if (opts.mode === 'package' && !opts.plurVersion) {
    console.error('[fatal] --mode package needs --plur-version <x.y.z> (install it with scripts/install-plur-package.sh)')
    process.exit(1)
  }
  if (opts.mode !== 'package' && (opts.plurVersion || opts.packageRerank || opts.userFactsPath || opts.profileRecall || opts.queryRewritePath)) {
    console.error('[fatal] --plur-version, --package-rerank, --user-facts, --profile-recall and --query-rewrite only apply to --mode package')
    process.exit(1)
  }
  if (opts.profileRecall && !opts.userFactsPath) {
    console.error('[fatal] --profile-recall searches the extracted user facts; pass --user-facts <file>')
    process.exit(1)
  }
  if (opts.preset && opts.preset !== 'mem0-paper') {
    console.error(`[fatal] --preset must be mem0-paper, got '${opts.preset}'`)
    process.exit(1)
  }
  if (!['longmemeval', 'locomo'].includes(opts.format)) {
    console.error(`[fatal] --format must be longmemeval|locomo, got '${opts.format}'`)
    process.exit(1)
  }
  applyPreset(opts, seen)
  if (!MODES.includes(opts.mode)) {
    console.error(`[fatal] --mode must be one of ${MODES.join('|')}, got '${opts.mode}'`)
    process.exit(1)
  }
  if (!['turn', 'chunk', 'session'].includes(opts.granularity)) {
    console.error(`[fatal] --granularity must be turn|chunk|session, got '${opts.granularity}'`)
    process.exit(1)
  }
  if (!['canonical_doc', 'llm_judge'].includes(opts.scoring)) {
    console.error(`[fatal] --scoring must be canonical_doc|llm_judge, got '${opts.scoring}'`)
    process.exit(1)
  }
  if (isControlMode(opts.mode) && opts.scoring !== 'llm_judge') {
    console.error(`[fatal] --mode ${opts.mode} is a control baseline and only works with --scoring llm_judge.`)
    process.exit(1)
  }
  if (!Number.isInteger(opts.runs) || opts.runs < 1) {
    console.error(`[fatal] --runs must be a positive integer, got '${opts.runs}'`)
    process.exit(1)
  }
  return opts
}

export interface Stats {
  n: number
  hit1: number
  hit5: number
  hit10: number
  total_latency_ms: number
}

const emptyStats = (): Stats => ({ n: 0, hit1: 0, hit5: 0, hit10: 0, total_latency_ms: 0 })

function makeEngram(idCounter: number, statement: string, source: string): Engram {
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
 * Turn one question's haystack into search units, at the requested granularity.
 * Returns the engrams plus, for each engram, which session (1-based) it came
 * from — that session number is what scoring checks against the answer sessions.
 *
 * Exported so it can be unit-tested without the full corpus.
 */
export function buildEngrams(
  q: Pick<LMEvalQuestion, 'question_id' | 'haystack_sessions'>,
  granularity: Granularity,
): { engrams: Engram[]; engramSession: number[] } {
  const engrams: Engram[] = []
  const engramSession: number[] = []
  let counter = 0

  for (let si = 0; si < q.haystack_sessions.length; si++) {
    const sessNum = si + 1
    const src = `pq:${q.question_id}:s${sessNum}`

    if (granularity === 'turn') {
      // One engram per message.
      for (const turn of q.haystack_sessions[si]) {
        const content = (turn?.content ?? '').trim()
        if (!content) continue
        engrams.push(makeEngram(counter++, content, src))
        engramSession.push(sessNum)
      }
      continue
    }

    // 'chunk' and 'session': first glue the session's messages into one page
    // (role-tagged), the way gbrain stores one markdown page per session.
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

/**
 * Collapse a rank-ordered list of session numbers to the highest-ranked unit
 * per session, preserving rank order (keep first occurrence). This is gbrain's
 * best-per-page dedup: after it, the top-K covers K *distinct* sessions, so a
 * single long session can no longer occupy several top-K slots.
 *
 * hit_1 is invariant under this transform (the top-ranked unit's session is
 * unchanged); only hit_5 / hit_10 can move, and only upward.
 *
 * Exported for unit testing.
 */
export function dedupeSessions(sessions: number[]): number[] {
  const seen = new Set<number>()
  const out: number[] = []
  for (const s of sessions) {
    if (seen.has(s)) continue
    seen.add(s)
    out.push(s)
  }
  return out
}

/** The variant tokens that namespace a checkpoint file, in filename order:
 *  `<question_id>[.<granularity>][.dedup].json`. 'turn' contributes no token,
 *  keeping the original `<id>.json` name for backward compatibility. */
function variantSuffix(granularity: Granularity, dedupSessions: boolean): string {
  const parts: string[] = []
  if (granularity !== 'turn') parts.push(granularity)
  if (dedupSessions) parts.push('dedup')
  return parts.length ? '.' + parts.join('.') : ''
}

/** Checkpoint filename for a question. Kept separate per granularity AND per
 *  dedup setting so runs with different scoring don't overwrite each other.
 *  Exported for unit testing. */
export function checkpointName(questionId: string, granularity: Granularity, dedupSessions: boolean): string {
  return `${questionId}${variantSuffix(granularity, dedupSessions)}.json`
}

/** Recover the (granularity, dedup) variant a checkpoint file was written under,
 *  by peeling tokens in reverse filename order (.json, then .dedup, then the
 *  granularity token). Returns null for non-checkpoint files. */
function fileVariant(fname: string): { granularity: Granularity; dedupSessions: boolean } | null {
  if (!fname.endsWith('.json')) return null
  let base = fname.slice(0, -'.json'.length)
  let dedupSessions = false
  if (base.endsWith('.dedup')) { dedupSessions = true; base = base.slice(0, -'.dedup'.length) }
  let granularity: Granularity = 'turn'
  if (base.endsWith('.chunk')) granularity = 'chunk'
  else if (base.endsWith('.session')) granularity = 'session'
  return { granularity, dedupSessions }
}

/** True if a checkpoint file belongs to the run we're currently performing.
 *  Exported for unit testing. */
export function checkpointMatches(fname: string, granularity: Granularity, dedupSessions: boolean): boolean {
  const v = fileVariant(fname)
  return v !== null && v.granularity === granularity && v.dedupSessions === dedupSessions
}

/**
 * Compute and log the corpus sha256 at load time (issue #9), so every run is
 * traceable to the exact bytes it measured on. If config/datasets.yaml pins a
 * checksum for a dataset whose file matches this corpus, cross-check it and warn
 * loudly on mismatch. Never throws — integrity reporting must not break a run.
 */
function reportCorpusIntegrity(corpusPath: string): { sha256: string; dataset: DatasetMeta | null } {
  const sha = sha256OfFile(corpusPath)
  console.log(`[setup] corpus_sha256=${sha}`)
  let dataset: DatasetMeta | null = null
  try {
    const cfg = loadDatasets()
    dataset = Object.values(cfg.datasets).find(
      m => path.basename(m.local) === path.basename(corpusPath),
    ) ?? null
    if (dataset) {
      const pin = (dataset.sha256 ?? '').trim()
      if (!/^[0-9a-f]{64}$/.test(pin)) {
        console.log(`[setup] dataset '${dataset.name}' is UNPINNED in datasets.yaml (record sha256 to lock reproducibility)`)
      } else if (pin === sha) {
        console.log(`[setup] corpus verified against pinned sha256 for '${dataset.name}'`)
      } else {
        console.warn(`[warn] corpus sha256 does NOT match the pin for '${dataset.name}'`)
        console.warn(`       expected ${pin}`)
        console.warn(`       actual   ${sha}  — results are NOT comparable to the pinned corpus`)
      }
    }
  } catch (err) {
    console.log(`[setup] dataset registry check skipped (${(err as Error).message})`)
  }
  return { sha256: sha, dataset }
}

/** One category's aggregate stats as a manifest CategoryStat (rates in [0,1]).
 *  When hasRetrieval is false (control modes) R@K is null — not applicable.
 *  Exported for unit testing. */
export function toCategoryStat(category: string, s: Stats, hasRetrieval: boolean): CategoryStat {
  return {
    category,
    n: s.n,
    r_at_1: hasRetrieval ? (s.n ? s.hit1 / s.n : 0) : null,
    r_at_5: hasRetrieval ? (s.n ? s.hit5 / s.n : 0) : null,
    r_at_10: hasRetrieval ? (s.n ? s.hit10 / s.n : 0) : null,
    avg_latency_ms: s.n ? s.total_latency_ms / s.n : 0,
  }
}

async function main(): Promise<void> {
  const opts = parseArgs(process.argv.slice(2))

  // Resolve --corpus: a datasets.yaml id (e.g. "locomo") → its local path +
  // format; otherwise treat the value as a path (format from --format). #12
  let corpusPath = opts.corpusPath
  let format = opts.format
  try {
    const byId = loadDatasets().datasets[opts.corpusPath]
    if (byId) {
      corpusPath = path.join(__dirname, '..', byId.local)
      format = byId.format ?? 'longmemeval'
    }
  } catch { /* registry unreadable — fall back to the raw path */ }

  console.log(`[setup] mode=${opts.mode} granularity=${opts.granularity} dedup_sessions=${opts.dedupSessions} top_k=${opts.topK} scoring=${opts.scoring} format=${format}${opts.preset ? ` preset=${opts.preset}` : ''} limit=${opts.limit ?? 'all'}`)
  console.log(`[setup] corpus=${corpusPath}`)
  if (!fs.existsSync(corpusPath)) {
    console.error(`[fatal] corpus not found at ${corpusPath}`)
    console.error(format === 'locomo'
      ? `        LOCOMO is CC BY-NC and not vendored — fetch locomo10.json and place it there (see config/datasets.yaml).`
      : `        run ./scripts/fetch-corpus.sh to download LongMemEval-S`)
    process.exit(1)
  }
  const { sha256: corpusSha, dataset: datasetMeta } = reportCorpusIntegrity(corpusPath)
  const lmeval: LMEvalQuestion[] = format === 'locomo'
    ? parseLocomo(fs.readFileSync(corpusPath, 'utf8'), { excludeAdversarial: opts.excludeAdversarial })
    : JSON.parse(fs.readFileSync(corpusPath, 'utf8'))
  console.log(`[setup] ${lmeval.length} questions loaded${format === 'locomo' ? ` (LOCOMO${opts.excludeAdversarial ? ', adversarial excluded' : ''})` : ''}`)
  const pool = opts.questionType ? lmeval.filter(q => q.question_type === opts.questionType) : lmeval
  if (opts.questionType) console.log(`[setup] question_type=${opts.questionType} (${pool.length} questions)`)
  const questions = opts.limit ? pool.slice(0, opts.limit) : pool

  let embedder: ReturnType<typeof getEmbedder> | null = null
  let embedderName: string | null = null
  if (opts.mode === 'hybrid' || opts.mode === 'rerank') {
    const name = resolveEmbedderName()
    embedderName = name
    console.log(`[setup] embedder=${name}`)
    embedder = getEmbedder(name)
  }
  let reranker: ReturnType<typeof getReranker> | null = null
  let rerankerName: string | null = null
  if (opts.mode === 'rerank') {
    const name = resolveRerankerName()
    const resolved = name === 'off' ? 'bge-reranker-v2-m3' : name
    rerankerName = resolved
    console.log(`[setup] reranker=${resolved}`)
    reranker = getReranker(resolved)
  }

  let plurPkg: Awaited<ReturnType<typeof loadPlurPackage>> | null = null
  if (opts.mode === 'package') {
    plurPkg = await loadPlurPackage(path.join(__dirname, '..'), opts.plurVersion!)
    console.log(`[setup] package=@plur-ai/core@${plurPkg.version} rerank=${opts.packageRerank} entry=${plurPkg.entry}`)
    if (process.env.PLUR_RERANKER) console.warn(`[warn] PLUR_RERANKER=${process.env.PLUR_RERANKER} is set; the package default arm is not the shipping default`)
  }
  const userFacts = opts.userFactsPath ? loadJsonlCache<string[]>(opts.userFactsPath) : null
  const rewrites = opts.queryRewritePath ? loadJsonlCache<string>(opts.queryRewritePath) : null
  if (userFacts) console.log(`[setup] user_facts=${opts.userFactsPath} sessions=${userFacts.size} profile_recall=${opts.profileRecall}`)
  if (rewrites) console.log(`[setup] query_rewrite=${opts.queryRewritePath} questions=${rewrites.size}`)

  // LLM-judge setup (#10). Only in --scoring llm_judge; gated on an API key
  // unless the offline mock judge is selected.
  let judge: Judge | null = null
  let answerGen: AnswerGenerator | null = null
  let judgePromptSha: string | null = null
  let judgeModel: string | null = null
  let answerModel: string | null = null
  if (opts.scoring === 'llm_judge') {
    const judgeName = resolveJudgeName()
    if (judgeName === 'openai' && !process.env.OPENAI_API_KEY?.trim()) {
      console.error('[fatal] --scoring llm_judge with PLUR_JUDGE=openai requires OPENAI_API_KEY.')
      console.error('        Set it, run PLUR_JUDGE=mock for an offline pass, or use --scoring canonical_doc.')
      process.exit(1)
    }
    const prompt = loadJudgePrompt()
    judgePromptSha = prompt.sha256
    // Precedence: explicit env > preset pin (opts.*Model) > provider default.
    const envJudge = process.env.PLUR_JUDGE_MODEL?.trim()
    const envAnswer = process.env.PLUR_ANSWER_MODEL?.trim()
    judgeModel = judgeName === 'mock' ? 'mock-judge' : (envJudge || opts.judgeModel || resolveJudgeModel())
    answerModel = judgeName === 'mock' ? 'mock-answer' : (envAnswer || opts.answerModel || resolveAnswerModel())
    judge = getJudge(judgeName, (q, g, p) => renderJudgePrompt(prompt.template, q, g, p), judgeModel)
    answerGen = getAnswerGenerator(judgeName, answerModel)
    console.log(`[setup] scoring=llm_judge judge=${judgeName} judge_model=${judgeModel} answer_model=${answerModel} runs=${opts.runs} prompt_sha=${judgePromptSha.slice(0, 12)}`)
  }

  // Methodology block — the audit record for this run (issue #7). The compact
  // hash is stamped into each checkpoint so a mixed-protocol results dir is
  // detected on resume; the full block is written to the run manifest.
  const methodology = buildMethodology({
    dataset: {
      name: datasetMeta?.name ?? path.basename(corpusPath),
      sha256: corpusSha,
      source: datasetMeta?.source ?? 'local',
      n_questions: datasetMeta?.n_questions ?? lmeval.length,
    },
    protocol: {
      style: 'per-question',
      granularity: opts.granularity,
      top_k: opts.topK,
      session_dedup: opts.dedupSessions,
    },
    system: {
      // Control baselines render as reference rows in comparison tables (#11).
      name: isControlMode(opts.mode) ? `control:${opts.mode}` : 'plur',
      mode: opts.mode,
      embedder: embedderName,
      reranker: rerankerName,
      vendored_core_ref: process.env.PLUR_VENDORED_CORE_REF?.trim() || null,
      // LOCOMO adapter records the speaker/role + dia-id mapping — the exact
      // point where mem0's run of Zep was disputed (#12).
      adapter_config: {
        ...(format === 'locomo'
          ? { format: 'locomo', exclude_adversarial: opts.excludeAdversarial, preset: opts.preset ?? null, speaker_role_mapping: 'turn.speaker → engram role; dia-id D<n>:<m> → session n' }
          : {}),
        ...(plurPkg
          ? {
              package: '@plur-ai/core', package_version: plurPkg.version, package_rerank: opts.packageRerank, ingest: 'saveEngrams', recall: 'recallHybridWithMeta', plur_reranker_env: process.env.PLUR_RERANKER ?? null,
              ...(opts.questionType ? { question_type: opts.questionType } : {}),
              ...(opts.userFactsPath ? { user_facts: { sha256: fileSha256(opts.userFactsPath), prompt_sha256: promptSha256(FACTS_PROMPT), placement: 'main store, one unit per fact' } } : {}),
              ...(opts.profileRecall ? { profile_recall: { gate: 'isAdviceQuery', store: 'facts only', fusion: 'rrf k=60' } } : {}),
              ...(opts.queryRewritePath ? { query_rewrite: { sha256: fileSha256(opts.queryRewritePath), prompt_sha256: promptSha256(REWRITE_PROMPT), fusion: 'rrf k=60' } } : {}),
            }
          : {}),
      },
    },
    comparability: { target: opts.comparabilityTarget, caveats: [] },
    scoring: opts.scoring === 'llm_judge'
      ? { metric: 'llm_judge_accuracy', judge_model: judgeModel, answer_model: answerModel, judge_prompt_sha256: judgePromptSha, runs: opts.runs }
      : { metric: 'canonical_doc_r@k', judge_model: null, answer_model: null, judge_prompt_sha256: null, runs: 1 },
    environment: collectEnvironment({
      repoRoot: path.join(__dirname, '..'),
      lockfilePath: path.join(__dirname, '../pnpm-lock.yaml'),
    }),
  })
  const methHash = methodologyHash(methodology)
  console.log(`[setup] methodology_hash=${methHash}`)

  const cats = new Map<string, Stats>()
  const overall = emptyStats()
  // llm_judge accumulators: correct-count per run across questions, plus tokens.
  const judgeRunHits = new Array<number>(opts.runs).fill(0)
  let judgeN = 0
  let tokensIn = 0
  let tokensOut = 0
  const startWall = Date.now()

  // A checkpoint counts as complete for THIS run only if it carries the judge
  // verdicts this scoring mode needs (canonical_doc needs none; llm_judge needs
  // one verdict per run). Incomplete checkpoints are ignored and recomputed, so
  // a dir from a smaller --runs is transparently upgraded.
  const checkpointComplete = (r: { judge_correct?: unknown }): boolean =>
    opts.scoring === 'canonical_doc' ||
    (Array.isArray(r.judge_correct) && r.judge_correct.length === opts.runs)

  if (opts.checkpointDir) {
    fs.mkdirSync(opts.checkpointDir, { recursive: true })
    const existing = fs.readdirSync(opts.checkpointDir).filter(f => checkpointMatches(f, opts.granularity, opts.dedupSessions))
    if (existing.length > 0) {
      console.log(`[resume] loading ${existing.length} existing checkpoints from ${opts.checkpointDir}`)
      let warnedLegacy = false
      for (const fname of existing) {
        try {
          const r = JSON.parse(fs.readFileSync(path.join(opts.checkpointDir, fname), 'utf8'))
          // Reject a results dir that mixes protocols (issue #7 acceptance).
          if (typeof r.methodology_hash === 'string') {
            if (r.methodology_hash !== methHash) {
              console.error(`[fatal] ${fname} was written under a different methodology (hash ${r.methodology_hash} != ${methHash}).`)
              console.error(`        This checkpoint dir mixes protocols — its numbers are not comparable. Use a fresh --checkpoint-dir.`)
              process.exit(1)
            }
          } else if (!warnedLegacy) {
            console.warn(`[warn] checkpoint ${fname} predates methodology stamping; cannot verify its protocol matches this run.`)
            warnedLegacy = true
          }
          // Ignore checkpoints that lack this run's judge verdicts — they get
          // recomputed and overwritten, so we must not pre-load their stats.
          if (!checkpointComplete(r)) continue
          const stats = cats.get(r.category) ?? emptyStats()
          stats.n++
          stats.hit1 += r.hit_1 ? 1 : 0
          stats.hit5 += r.hit_5 ? 1 : 0
          stats.hit10 += r.hit_10 ? 1 : 0
          stats.total_latency_ms += r.latency_ms
          cats.set(r.category, stats)
          overall.n++
          overall.hit1 += r.hit_1 ? 1 : 0
          overall.hit5 += r.hit_5 ? 1 : 0
          overall.hit10 += r.hit_10 ? 1 : 0
          overall.total_latency_ms += r.latency_ms
          if (opts.scoring === 'llm_judge' && Array.isArray(r.judge_correct)) {
            judgeN++
            r.judge_correct.forEach((c: boolean, ri: number) => { if (c) judgeRunHits[ri]++ })
            tokensIn += r.judge_tokens_in ?? 0
            tokensOut += r.judge_tokens_out ?? 0
          }
        } catch { /* corrupt checkpoint, will redo */ }
      }
    }
  }

  for (let qi = 0; qi < questions.length; qi++) {
    const q = questions[qi]

    if (opts.checkpointDir) {
      const cp = path.join(opts.checkpointDir, checkpointName(q.question_id, opts.granularity, opts.dedupSessions))
      if (fs.existsSync(cp)) {
        try {
          if (checkpointComplete(JSON.parse(fs.readFileSync(cp, 'utf8')))) continue
        } catch { /* unreadable — fall through and recompute */ }
      }
    }

    // Build the context the answer model sees, and (retrieval modes only) score
    // Recall@K. Control modes do no retrieval:
    //   full-context → the whole haystack; no-memory → nothing (question only).
    let contextUnits: string[]
    let hit_1 = false, hit_5 = false, hit_10 = false
    let lat_ms = 0

    if (isControlMode(opts.mode)) {
      contextUnits = opts.mode === 'full-context'
        ? buildEngrams(q, 'session').engrams.map(e => (e.statement ?? '').trim()).filter(Boolean)
        : []
    } else {
      const { engrams, engramSession } = buildEngrams(q, opts.granularity)
      if (engrams.length === 0) continue

      const canonical = new Set<number>()
      for (let i = 0; i < q.haystack_session_ids.length; i++) {
        if (q.answer_session_ids.includes(q.haystack_session_ids[i])) {
          canonical.add(i + 1)
        }
      }
      if (canonical.size === 0) continue

      const t0 = process.hrtime.bigint()
      let results: Engram[] = []
      let pkgSessions: number[] | null = null
      let pkgStatements: string[] = []
      if (opts.mode === 'package') {
        const factUnits: Array<{ text: string; session: number }> = []
        if (userFacts) {
          q.haystack_session_ids.forEach((sid, i) => {
            const facts = userFacts.get(sid)
            if (!facts) throw new Error(`no extracted facts for session ${sid} of ${q.question_id}; build the cache with scripts/extract-user-facts.ts facts`)
            for (const f of facts) factUnits.push({ text: f, session: i + 1 })
          })
        }
        let extraQueries: string[] | undefined
        if (rewrites) {
          const rw = rewrites.get(q.question_id)
          if (!rw) throw new Error(`no query rewrite for ${q.question_id}; build the cache with scripts/extract-user-facts.ts rewrite`)
          extraQueries = [rw]
        }
        const r = await packageSearch({
          Plur: plurPkg!.Plur,
          store: plurPkg!.store,
          units: [
            ...engrams.map((e, i) => ({ text: e.statement ?? '', session: engramSession[i] })),
            ...factUnits,
          ],
          profileUnits: opts.profileRecall && isAdviceQuery(q.question) ? factUnits : undefined,
          extraQueries,
          query: q.question,
          topK: opts.topK,
          rerank: opts.packageRerank,
          questionId: q.question_id,
        })
        pkgSessions = r.rankedSessions
        pkgStatements = r.statements
      } else if (opts.mode === 'bm25') {
        results = searchEngrams(engrams, q.question, opts.topK)
      } else {
        const fetchN = opts.mode === 'rerank' ? Math.max(opts.topK, 50) : opts.topK
        const bm25 = searchEngrams(engrams, q.question, Math.min(engrams.length, fetchN * 3))
        const adapter = embedder!
        const texts = engrams.map(engramSearchText)
        const [queryVec, engramVecs] = await Promise.all([
          adapter.embed(q.question),
          adapter.embedBatch(texts),
        ])
        const vecScores: Array<{ engram: Engram; score: number }> = []
        for (let i = 0; i < engrams.length; i++) {
          vecScores.push({ engram: engrams[i], score: cosineSim(queryVec, engramVecs[i]) })
        }
        vecScores.sort((a, b) => b.score - a.score)
        const vecTop = vecScores.slice(0, Math.min(engrams.length, fetchN * 2)).map(s => s.engram)
        const merged = rrfMerge([bm25, vecTop])
        if (opts.mode === 'rerank') {
          const reranked = await applyReranker(merged, q.question, { reranker: reranker! })
          results = reranked.engrams.slice(0, opts.topK)
        } else {
          results = merged.slice(0, opts.topK)
        }
      }
      lat_ms = Number(process.hrtime.bigint() - t0) / 1e6

      const idToSession = new Map<string, number>()
      for (let i = 0; i < engrams.length; i++) {
        idToSession.set(engrams[i].id, engramSession[i])
      }
      const rankedSessions = pkgSessions ?? results.map(r => idToSession.get(r.id) ?? -1)
      // With --dedup-sessions, score over distinct sessions (gbrain best-per-page).
      const sessions = opts.dedupSessions ? dedupeSessions(rankedSessions) : rankedSessions
      hit_1 = sessions.length > 0 && canonical.has(sessions[0])
      hit_5 = sessions.slice(0, 5).some(s => canonical.has(s))
      hit_10 = sessions.slice(0, 10).some(s => canonical.has(s))
      contextUnits = pkgSessions
        ? pkgStatements.filter(Boolean)
        : results.slice(0, opts.topK).map(r => (r.statement ?? '').trim()).filter(Boolean)
    }

    // R@K accumulators (controls contribute 0 hits; rendered as null, not 0%).
    const stats = cats.get(q.question_type) ?? emptyStats()
    stats.n++
    stats.hit1 += hit_1 ? 1 : 0
    stats.hit5 += hit_5 ? 1 : 0
    stats.hit10 += hit_10 ? 1 : 0
    stats.total_latency_ms += lat_ms
    cats.set(q.question_type, stats)
    overall.n++
    overall.hit1 += hit_1 ? 1 : 0
    overall.hit5 += hit_5 ? 1 : 0
    overall.hit10 += hit_10 ? 1 : 0
    overall.total_latency_ms += lat_ms

    // llm_judge: generate an answer from the context and judge it, `runs` times,
    // for accuracy ± SD (#10). Verdicts are checkpointed (resumable/re-judgeable).
    let judgeFields: Record<string, unknown> = {}
    if (opts.scoring === 'llm_judge') {
      const gold = String(q.answer)
      const judgeCorrect: boolean[] = []
      let qTokIn = 0
      let qTokOut = 0
      for (let r = 0; r < opts.runs; r++) {
        const jr = await judgeQuestion({ question: q.question, gold, contextUnits, answerGen: answerGen!, judge: judge! })
        judgeCorrect.push(jr.correct)
        qTokIn += jr.tokens_in
        qTokOut += jr.tokens_out
      }
      judgeN++
      judgeCorrect.forEach((c, ri) => { if (c) judgeRunHits[ri]++ })
      tokensIn += qTokIn
      tokensOut += qTokOut
      judgeFields = { judge_correct: judgeCorrect, judge_tokens_in: qTokIn, judge_tokens_out: qTokOut }
    }

    if (opts.checkpointDir) {
      const cp = path.join(opts.checkpointDir, checkpointName(q.question_id, opts.granularity, opts.dedupSessions))
      const cpTmp = cp + '.tmp'
      fs.writeFileSync(
        cpTmp,
        JSON.stringify({
          schema_version: 1,
          methodology_hash: methHash,
          question_id: q.question_id,
          category: q.question_type,
          mode: opts.mode,
          granularity: opts.granularity,
          dedup_sessions: opts.dedupSessions,
          hit_1, hit_5, hit_10, latency_ms: lat_ms,
          ...judgeFields,
        }, null, 0) + '\n',
      )
      fs.renameSync(cpTmp, cp)
    }

    if ((qi + 1) % 25 === 0 || qi + 1 === questions.length) {
      const wallSec = (Date.now() - startWall) / 1000
      const progress = isControlMode(opts.mode)
        ? `judged=${judgeN} tokens_in=${tokensIn}`
        : `R@5=${(overall.hit5 / overall.n * 100).toFixed(1)}% R@1=${(overall.hit1 / overall.n * 100).toFixed(1)}% lat_avg=${(overall.total_latency_ms / overall.n).toFixed(0)}ms`
      console.log(`[run] ${qi + 1}/${questions.length} ${progress} wall=${wallSec.toFixed(0)}s`)
    }
  }

  console.log()
  console.log(`Per-question protocol — mode=${opts.mode} granularity=${opts.granularity} dedup_sessions=${opts.dedupSessions} scoring=${opts.scoring}`)
  console.log(`Retrieval scoring: canonical_doc (any top-K unit from a LongMemEval answer_session)`)
  if (opts.dedupSessions) {
    console.log(`         + session dedup: top-K collapsed to distinct sessions (gbrain best-per-page parity)`)
  }
  if (opts.granularity !== 'chunk') {
    console.log(`NOTE: granularity=${opts.granularity}. For a fair gbrain comparison, use --granularity chunk.`)
  }
  if (isControlMode(opts.mode)) {
    console.log()
    console.log(`Control baseline '${opts.mode}' — no retrieval, Recall@K not applicable.`)
    console.log(`Accuracy is below; token cost is the efficiency signal (full-context sends the whole haystack).`)
  } else {
    console.log()
    console.log(
      `  ${'Category'.padEnd(30)} ${'N'.padStart(4)}  ${'R@1'.padStart(7)} ${'R@5'.padStart(7)} ${'R@10'.padStart(7)}  ${'avg ms'.padStart(8)}`,
    )
    const dash = '-'
    console.log(
      `  ${dash.repeat(30)} ${dash.repeat(4)}  ${dash.repeat(7)} ${dash.repeat(7)} ${dash.repeat(7)}  ${dash.repeat(8)}`,
    )
    for (const cat of [...cats.keys()].sort()) {
      const s = cats.get(cat)!
      console.log(
        `  ${cat.padEnd(30)} ${String(s.n).padStart(4)}  ` +
          `${(s.hit1 / s.n * 100).toFixed(1).padStart(6)}% ` +
          `${(s.hit5 / s.n * 100).toFixed(1).padStart(6)}% ` +
          `${(s.hit10 / s.n * 100).toFixed(1).padStart(6)}%  ` +
          `${(s.total_latency_ms / s.n).toFixed(0).padStart(8)}`,
      )
    }
    console.log(
      `  ${dash.repeat(30)} ${dash.repeat(4)}  ${dash.repeat(7)} ${dash.repeat(7)} ${dash.repeat(7)}  ${dash.repeat(8)}`,
    )
    const s = overall
    console.log(
      `  ${'OVERALL'.padEnd(30)} ${String(s.n).padStart(4)}  ` +
        `${(s.hit1 / s.n * 100).toFixed(1).padStart(6)}% ` +
        `${(s.hit5 / s.n * 100).toFixed(1).padStart(6)}% ` +
        `${(s.hit10 / s.n * 100).toFixed(1).padStart(6)}%  ` +
        `${(s.total_latency_ms / s.n).toFixed(0).padStart(8)}`,
    )
    console.log()
    console.log('References (LongMemEval-S, per-question canonical-doc scoring):')
    console.log('  gbrain published (text-embedding-3-large + hybrid + rerank): R@5 = 97.6%')
    console.log('  gbrain published (BM25-only baseline):                       R@5 = 19.8%')
    console.log('  PLUR own measurements (2026-06-03, this harness, TURN granularity):')
    console.log('    BM25-only (turn):                                          R@5 = 93.2%')
    console.log('    Hybrid bge-small (turn):                                   R@5 = 96.2%')
    console.log('  NOTE: gbrain indexes at CHUNK granularity — these turn-granularity')
    console.log('        numbers are NOT directly comparable. Re-run with --granularity chunk.')
  }

  // llm_judge accuracy ± SD over runs (#10).
  let accuracy: ReturnType<typeof aggregateRuns> | null = null
  let cost: { tokens_in: number; tokens_out: number } | null = null
  if (opts.scoring === 'llm_judge') {
    accuracy = aggregateRuns(judgeRunHits.map(h => (judgeN ? h / judgeN : 0)))
    cost = { tokens_in: tokensIn, tokens_out: tokensOut }
    console.log()
    console.log(`LLM-judge accuracy (n=${judgeN}, runs=${opts.runs}, judge=${judgeModel}, answer=${answerModel}):`)
    console.log(`  mean=${(accuracy.mean * 100).toFixed(1)}% ± ${(accuracy.sd * 100).toFixed(1)}pp   per-run=[${accuracy.per_run.map(x => (x * 100).toFixed(1)).join(', ')}]`)
    console.log(`  tokens in=${tokensIn} out=${tokensOut}`)
  }

  // Run manifest — the citable artifact (issue #7). Full methodology block plus
  // aggregate stats; checkpoints stay per-question.
  const now = new Date()
  const stamp = now.toISOString().slice(0, 19).replace(/[-:]/g, '').replace('T', '-')
  const runId = `${opts.mode}-${opts.granularity}-${stamp}`
  const manifest = validateManifest({
    run_id: runId,
    generated_at: now.toISOString(),
    methodology,
    methodology_hash: methHash,
    stats: {
      overall: toCategoryStat('OVERALL', overall, !isControlMode(opts.mode)),
      per_category: [...cats.keys()].sort().map(c => toCategoryStat(c, cats.get(c)!, !isControlMode(opts.mode))),
    },
    accuracy,
    cost,
  })
  const manifestDir = path.join('results', runId)
  fs.mkdirSync(manifestDir, { recursive: true })
  const manifestPath = path.join(manifestDir, 'manifest.json')
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n')
  console.log()
  console.log(`Manifest: ${manifestPath}`)
}

// Only run the benchmark when this file is executed directly (not when it is
// imported, e.g. by the unit tests).
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch(err => {
    console.error('[fatal]', err)
    process.exit(1)
  })
}
