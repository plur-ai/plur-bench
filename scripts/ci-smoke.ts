#!/usr/bin/env npx tsx
/**
 * Keyless CI smoke (#13). No real corpus, no external API.
 *
 *   1. Run the per-question harness on the committed fixture corpus
 *      (--mode bm25 --scoring canonical_doc).
 *   2. Assert the run produced a schema-valid manifest and that fixture R@5
 *      lands in a pinned band.
 *   3. Render the comparison report from that manifest + the published registry
 *      and assert it matches the committed golden file.
 *
 * Exit 0 on success, 1 on any failure. Run via `pnpm ci-smoke`.
 */
import { execFileSync } from 'child_process'
import * as fs from 'fs'
import * as os from 'os'
import * as path from 'path'
import { fileURLToPath } from 'url'
import { validateManifest } from '../benchmark/methodology.ts'
import { renderComparison } from '../benchmark/report.ts'
import { loadPublished } from '../benchmark/published.ts'

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..')
const CORPUS = path.join(ROOT, 'corpus/fixture-longmemeval.json')
const RESULTS = path.join(ROOT, 'results')
const GOLDEN = path.join(ROOT, 'test/golden/fixture-comparison.md')
const R5_BAND: [number, number] = [0.8, 1.0]

function fail(msg: string): never {
  console.error(`[ci-smoke] FAIL: ${msg}`)
  process.exit(1)
}

function main(): void {
  const cp = fs.mkdtempSync(path.join(os.tmpdir(), 'ci-smoke-cp-'))
  const before = fs.existsSync(RESULTS) ? new Set(fs.readdirSync(RESULTS)) : new Set<string>()

  console.log('[ci-smoke] running harness on the fixture corpus...')
  execFileSync('npx', [
    'tsx', 'benchmark/per-question.ts',
    '--mode', 'bm25', '--scoring', 'canonical_doc',
    '--corpus', CORPUS, '--checkpoint-dir', cp,
  ], { cwd: ROOT, stdio: 'inherit' })
  fs.rmSync(cp, { recursive: true, force: true })

  // Find the run dir this invocation created.
  const after = fs.readdirSync(RESULTS).filter(d => d.startsWith('bm25-turn-') && !before.has(d))
  if (after.length !== 1) fail(`expected exactly 1 new run dir, found ${after.length}`)
  const manifestPath = path.join(RESULTS, after[0], 'manifest.json')

  // 1. schema-valid manifest
  let manifest
  try { manifest = validateManifest(JSON.parse(fs.readFileSync(manifestPath, 'utf8'))) }
  catch (e) { fail(`manifest is not schema-valid: ${(e as Error).message}`) }

  // 2. R@5 in the pinned band
  const r5 = manifest.stats.overall.r_at_5
  if (r5 === null || r5 < R5_BAND[0] || r5 > R5_BAND[1]) {
    fail(`fixture R@5=${r5} outside pinned band [${R5_BAND[0]}, ${R5_BAND[1]}]`)
  }
  console.log(`[ci-smoke] manifest OK; fixture R@5=${(r5 * 100).toFixed(1)}%`)

  // 3. report matches golden (or, with --bless, regenerate it)
  const rendered = renderComparison([manifest], loadPublished()).trim()
  if (process.argv.includes('--bless')) {
    fs.mkdirSync(path.dirname(GOLDEN), { recursive: true })
    fs.writeFileSync(GOLDEN, rendered + '\n')
    console.log(`[ci-smoke] blessed golden at ${GOLDEN}`)
    return
  }
  if (!fs.existsSync(GOLDEN)) fail(`golden missing at ${GOLDEN} — generate with: pnpm ci-smoke:bless`)
  const golden = fs.readFileSync(GOLDEN, 'utf8').trim()
  if (rendered !== golden) {
    fail('report output differs from golden. If intentional (registry/report changed), run: pnpm ci-smoke:bless')
  }
  console.log('[ci-smoke] report matches golden')
  console.log('[ci-smoke] PASS')
}

main()
