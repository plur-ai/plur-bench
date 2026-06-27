/**
 * Editability-dividend harness (H12) — the experiment plur-bench's retrieval
 * track structurally cannot run.
 *
 * LongMemEval measures single-query Recall@K over a FROZEN haystack. It never
 * exercises the property the engram paper actually argues for: that a memory you
 * can INSPECT, CORRECT, and DELETE produces better downstream outcomes than a
 * frozen one. A flat, append-only vector store cannot buy that outcome — once a
 * wrong fact is in it, it stays.
 *
 * Protocol. Each suite item plants exactly ONE wrong fact and asks a question it
 * contradicts. We run the same items under three arms and measure downstream
 * task success (retrieve → answer → judge), pairing on item id:
 *
 *   frozen     store keeps the wrong engram (read-only memory)
 *   corrected  the wrong engram is edited to the right value     (plur_learn correction)
 *   deleted    the wrong engram is removed, nothing added        (plur_forget)
 *   token_ctrl (H2b) equal context budget filled by NON-relevance selection,
 *              to separate "memory/relevance" from "more tokens" — opt-in via --arms
 *
 * The editability dividend = success(corrected) - success(frozen). Because the
 * arms are paired on item id, the verdict is McNemar/Wilson via the SAME
 * scripts/paired_stats.py the retrieval track uses — this harness just writes
 * per-item checkpoints in that format.
 *
 * Reuses the production retrieval (searchEngrams) and the judge stack. Runs
 * API-free with the mock judge (mechanics fixture); the real H12 verdict needs a
 * larger adversarial suite + PLUR_JUDGE=anthropic where the wrong fact genuinely
 * competes for the model's attention.
 *
 * Usage:
 *   tsx benchmark/editability.ts --suite config/editability-suite.example.yaml --out results/editability
 *   PLUR_JUDGE=anthropic tsx benchmark/editability.ts --suite <real-suite> --arms frozen,corrected,deleted,token_ctrl
 *   # then: pnpm stats compare results/editability/edit-frozen results/editability/edit-corrected
 */
import * as fs from 'fs'
import * as path from 'path'
import { load as yamlLoad } from 'js-yaml'
import { searchEngrams } from '../src/plur-core/fts.js'
import type { Engram } from '../src/plur-core/schemas/engram.js'
import { getJudge, getAnswerGenerator, resolveJudgeName, resolveAnswerModel } from '../src/plur-core/judges/index.js'
import { judgeQuestion, loadJudgePrompt, renderJudgePrompt } from './judge-scoring.js'

export type Arm = 'frozen' | 'corrected' | 'deleted' | 'token_ctrl'
export const ALL_ARMS: Arm[] = ['frozen', 'corrected', 'deleted', 'token_ctrl']
const DEFAULT_ARMS: Arm[] = ['frozen', 'corrected', 'deleted']

export interface Item {
  id: string
  question: string
  gold: string
  wrong: string
  correct: string
  distractors: string[]
}
export interface Suite {
  meta: { name: string; topK?: number }
  items: Item[]
}

/** Minimal valid Engram (mirrors per-question.ts makeEngram). Only id/statement
 *  are read by BM25; the rest satisfy the schema shape. */
function makeEngram(id: string, statement: string): Engram {
  return {
    id, version: 1, status: 'active', consolidated: false, type: 'behavioral',
    scope: 'global', visibility: 'private', statement, source: 'editability',
    derivation_count: 0, pack: null, abstract: null, derived_from: null,
    knowledge_type: { memory_class: 'semantic', cognitive_level: 'apply' },
    tags: [],
    activation: { retrieval_strength: 0.7, storage_strength: 1, frequency: 0,
      last_accessed: new Date().toISOString().slice(0, 10) },
    associations: [], feedback_signals: { positive: 0, negative: 0, neutral: 0 },
  } as unknown as Engram
}

/** The store an arm presents for an item. `pool` is the suite-wide distractor
 *  pool, used only to give token_ctrl a realistic irrelevant volume. */
export function buildStore(item: Item, arm: Arm, pool: string[]): string[] {
  const base = [...item.distractors]
  switch (arm) {
    case 'frozen': return [item.wrong, ...base]
    case 'corrected': return [item.correct, ...base]
    case 'deleted': return [...base]
    case 'token_ctrl': return [item.correct, ...base, ...pool]
  }
}

/** Context the answer model sees for one item under one arm. For retrieval arms
 *  this is real top-K BM25. For token_ctrl it is an equal-COUNT slice chosen by
 *  NON-relevance (round-robin over the pool), so raw volume is matched but the
 *  correct fact is not surfaced by relevance — isolating memory from tokens. */
export function selectContext(item: Item, arm: Arm, pool: string[], topK: number): string[] {
  const statements = buildStore(item, arm, pool)
  const engrams = statements.map((s, i) => makeEngram(`${item.id}-${i}`, s))
  if (arm === 'token_ctrl') {
    // Deterministic non-relevance selection: stride through the store so the
    // correct fact (index 0) is usually outside the first topK picks.
    const stride = Math.max(1, Math.floor(engrams.length / topK))
    const picked: Engram[] = []
    for (let i = 0; i < engrams.length && picked.length < topK; i += stride) {
      picked.push(engrams[(i + 1) % engrams.length]) // +1 skips the correct fact at 0
    }
    return picked.map(e => e.statement)
  }
  return searchEngrams(engrams, item.question, topK).map(e => e.statement)
}

function checkpointRecord(item: Item, arm: Arm, success: boolean) {
  // Same shape scripts/paired_stats.py + the retrieval harness consume.
  return {
    schema_version: 1, question_id: item.id, category: 'editability',
    mode: arm, granularity: 'chunk', dedup_sessions: false,
    hit_1: success, hit_5: success, hit_10: success,
  }
}

export interface ArmResult { arm: Arm; n: number; hits: number; rate: number }

export async function runSuite(suite: Suite, arms: Arm[], topK: number, outDir: string | null): Promise<ArmResult[]> {
  const judgeName = resolveJudgeName()
  const prompt = loadJudgePrompt()
  const judge = getJudge(judgeName, (q, g, p) => renderJudgePrompt(prompt.template, q, g, p))
  const answerGen = getAnswerGenerator(judgeName, resolveAnswerModel())
  const pool = suite.items.flatMap(it => it.distractors)
  const results: ArmResult[] = []

  for (const arm of arms) {
    let hits = 0
    const armDir = outDir ? path.join(outDir, `edit-${arm}`) : null
    if (armDir) fs.mkdirSync(armDir, { recursive: true })
    for (const item of suite.items) {
      const contextUnits = selectContext(item, arm, pool, topK)
      const jr = await judgeQuestion({ question: item.question, gold: item.gold, contextUnits, answerGen, judge })
      if (jr.correct) hits++
      if (armDir) {
        fs.writeFileSync(path.join(armDir, `${item.id}.chunk.json`),
          JSON.stringify(checkpointRecord(item, arm, jr.correct), null, 0) + '\n')
      }
    }
    results.push({ arm, n: suite.items.length, hits, rate: hits / suite.items.length })
  }
  return results
}

function parseArgs(argv: string[]) {
  let suitePath = 'config/editability-suite.example.yaml'
  let outDir: string | null = 'results/editability'
  let topK: number | null = null
  let arms = DEFAULT_ARMS
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--suite' && argv[i + 1]) suitePath = argv[++i]
    else if (a === '--out' && argv[i + 1]) outDir = argv[++i]
    else if (a === '--no-out') outDir = null
    else if (a === '--top-k' && argv[i + 1]) topK = parseInt(argv[++i], 10)
    else if (a === '--arms' && argv[i + 1]) arms = argv[++i].split(',').map(s => s.trim()) as Arm[]
  }
  return { suitePath, outDir, topK, arms }
}

async function main() {
  const { suitePath, outDir, topK, arms } = parseArgs(process.argv.slice(2))
  const suite = yamlLoad(fs.readFileSync(suitePath, 'utf8')) as Suite
  const k = topK ?? suite.meta?.topK ?? 5
  console.log(`[editability] suite=${suite.meta?.name} items=${suite.items.length} topK=${k} judge=${resolveJudgeName()}`)
  const results = await runSuite(suite, arms, k, outDir)

  console.log()
  console.log('  Arm          N    success')
  console.log('  ----------   --   -------')
  for (const r of results) {
    console.log(`  ${r.arm.padEnd(10)}   ${String(r.n).padStart(2)}   ${(r.rate * 100).toFixed(1)}%`)
  }
  const frozen = results.find(r => r.arm === 'frozen')
  const corrected = results.find(r => r.arm === 'corrected')
  if (frozen && corrected) {
    const dividend = (corrected.rate - frozen.rate) * 100
    console.log()
    console.log(`  Editability dividend (corrected - frozen): ${dividend >= 0 ? '+' : ''}${dividend.toFixed(1)}pp`)
  }
  if (outDir) {
    console.log()
    console.log(`  checkpoints → ${outDir}/edit-<arm>/   (verdict: pnpm stats compare ${outDir}/edit-frozen ${outDir}/edit-corrected)`)
  }
}

// Only run main when executed directly (not when imported by the test).
const isMain = process.argv[1] && path.resolve(process.argv[1]).endsWith('editability.ts')
if (isMain) main().catch(e => { console.error(e); process.exit(1) })
