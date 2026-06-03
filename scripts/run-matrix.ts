#!/usr/bin/env tsx
/**
 * Matrix runner — reads config/matrix.yaml, iterates each combination,
 * runs the benchmark harness, saves results.
 *
 * Designed to be resumable: each completed run writes a sentinel file;
 * the runner skips runs that already have results.
 */
import * as fs from 'fs'
import * as path from 'path'
import yaml from 'js-yaml'
import { execSync } from 'child_process'

interface MatrixEntry {
  embedder: string
  reranker: string
  intent_routing?: 'on' | 'off'
  search_mode?: 'hybrid' | 'bm25' | 'semantic'
  label?: string
}

interface Matrix {
  corpus: {
    name: string
    path: string
    iterations: number | null
  }
  defaults: {
    intent_routing: 'on' | 'off'
    scoring: string[]
    llm_judge_model?: string
    llm_judge_runs?: number
  }
  runs: MatrixEntry[]
}

function parseArgs(argv: string[]): Record<string, string> {
  const out: Record<string, string> = {}
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a.startsWith('--') && argv[i + 1]) {
      out[a.slice(2)] = argv[++i]
    }
  }
  return out
}

function runLabel(entry: MatrixEntry, defaults: Matrix['defaults']): string {
  if (entry.label) return entry.label
  const intent = entry.intent_routing ?? defaults.intent_routing
  const mode = entry.search_mode ?? 'hybrid'
  return `${entry.embedder}-${entry.reranker}-intent-${intent}-${mode}`
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2))
  const matrixPath = args.matrix ?? 'config/matrix.yaml'
  const corpusPath = args.corpus ?? 'corpus/longmemeval-s.yaml'
  const resultsDir = args['results-dir'] ?? 'results'

  const matrix = yaml.load(fs.readFileSync(matrixPath, 'utf8')) as Matrix
  fs.mkdirSync(resultsDir, { recursive: true })

  console.log(`[matrix] ${matrix.runs.length} runs queued`)
  console.log(`[matrix] corpus: ${corpusPath}`)
  console.log(`[matrix] results: ${resultsDir}`)
  console.log()

  for (let i = 0; i < matrix.runs.length; i++) {
    const entry = matrix.runs[i]
    const label = runLabel(entry, matrix.defaults)
    const outDir = path.join(resultsDir, label)
    const sentinel = path.join(outDir, 'DONE')

    if (fs.existsSync(sentinel)) {
      console.log(`[${i + 1}/${matrix.runs.length}] SKIP ${label} — already complete`)
      continue
    }

    console.log(`[${i + 1}/${matrix.runs.length}] RUN ${label}`)
    fs.mkdirSync(outDir, { recursive: true })

    const env: Record<string, string> = {
      ...process.env as Record<string, string>,
      PLUR_EMBEDDER: entry.embedder,
      PLUR_RERANKER: entry.reranker,
      PLUR_INTENT_ROUTING: entry.intent_routing ?? matrix.defaults.intent_routing,
    }

    // Build the harness command. The harness lives in benchmark/run.ts
    // (vendored from the plur monorepo, version-pinned via @plur-ai/core).
    const args_: string[] = [
      'tsx', 'benchmark/run.ts',
      '--corpus', corpusPath,
      '--embedder', entry.embedder,
      '--rerank', entry.reranker === 'off' ? 'off' : 'on',
      '--search-mode', entry.search_mode ?? 'hybrid',
      '--output', outDir,
    ]
    if (matrix.corpus.iterations !== null) {
      args_.push('--iterations', String(matrix.corpus.iterations))
    }

    const start = Date.now()
    try {
      execSync(args_.join(' '), {
        env,
        stdio: ['inherit', 'inherit', 'inherit'],
      })
      const elapsedMs = Date.now() - start
      fs.writeFileSync(sentinel, `${new Date().toISOString()} elapsed_ms=${elapsedMs}\n`)
      console.log(`[${i + 1}/${matrix.runs.length}] DONE ${label} in ${(elapsedMs / 1000).toFixed(0)}s\n`)
    } catch (err) {
      console.error(`[${i + 1}/${matrix.runs.length}] FAIL ${label}: ${(err as Error).message}`)
      fs.writeFileSync(path.join(outDir, 'ERROR'), `${new Date().toISOString()} ${(err as Error).message}\n`)
      // Continue with remaining runs; one failure shouldn't tank the matrix.
    }
  }

  console.log('[matrix] all runs processed')
}

main().catch(err => {
  console.error('[matrix] fatal:', err)
  process.exit(1)
})
