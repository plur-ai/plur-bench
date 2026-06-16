#!/usr/bin/env npx tsx
/**
 * Verify a corpus file against its pinned sha256 (issue #9).
 *
 * Usage:
 *   npx tsx scripts/verify-corpus.ts --dataset longmemeval-s
 *   npx tsx scripts/verify-corpus.ts --file corpus/longmemeval_s.json --expect <sha256>
 *
 * Exit codes (so shell callers like fetch-corpus.sh can branch):
 *   0  match     — file checksum equals the pin
 *   1  mismatch  — checksum differs (corrupt / partial / wrong file)
 *   2  unpinned  — no pin to compare against; prints the computed digest to record
 *   3  missing   — file not found, or bad arguments
 */
import { pathToFileURL } from 'url'
import { loadDatasets, verifyCorpus, DEFAULT_DATASETS_CONFIG } from '../benchmark/corpus.ts'

interface Args { dataset?: string; file?: string; expect?: string; config: string }

function parseArgs(argv: string[]): Args {
  const args: Args = { config: DEFAULT_DATASETS_CONFIG }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--dataset' && argv[i + 1]) args.dataset = argv[++i]
    else if (a === '--file' && argv[i + 1]) args.file = argv[++i]
    else if (a === '--expect' && argv[i + 1]) args.expect = argv[++i]
    else if (a === '--config' && argv[i + 1]) args.config = argv[++i]
  }
  return args
}

function main(): number {
  const args = parseArgs(process.argv.slice(2))

  let filePath: string
  let expected: string | null | undefined
  let label: string

  if (args.dataset) {
    const cfg = loadDatasets(args.config)
    const meta = cfg.datasets[args.dataset]
    if (!meta) {
      console.error(`[verify] unknown dataset '${args.dataset}' in ${args.config}`)
      console.error(`         known: ${Object.keys(cfg.datasets).join(', ')}`)
      return 3
    }
    filePath = meta.local
    expected = meta.sha256
    label = meta.name
  } else if (args.file) {
    filePath = args.file
    expected = args.expect
    label = args.file
  } else {
    console.error('[verify] need --dataset <key> or --file <path>')
    return 3
  }

  const res = verifyCorpus(filePath, expected)
  switch (res.status) {
    case 'match':
      console.log(`[verify] OK — ${label} matches pinned sha256 (${res.actual})`)
      return 0
    case 'mismatch':
      console.error(`[verify] MISMATCH — ${label}`)
      console.error(`         expected: ${res.expected}`)
      console.error(`         actual:   ${res.actual}`)
      console.error(`         the file is corrupt, partial, or not the pinned release. Refusing.`)
      return 1
    case 'unpinned':
      console.error(`[verify] UNPINNED — ${label} has no pinned sha256 yet.`)
      console.error(`         computed: ${res.actual}`)
      console.error(`         If this is the official release, record it as the dataset's sha256 and re-run.`)
      return 2
    case 'missing':
      console.error(`[verify] MISSING — ${filePath} not found. Run ./scripts/fetch-corpus.sh first.`)
      return 3
  }
}

// Only run when executed directly (not when imported, e.g. by tests).
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exit(main())
}
