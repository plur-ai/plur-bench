/**
 * Corpus integrity (issue #9).
 *
 * Reproducibility starts at the dataset: two people running the harness must
 * provably use byte-identical corpora. This module computes the sha256 of a
 * corpus file, loads the `config/datasets.yaml` registry, and verifies a corpus
 * against its pinned checksum.
 *
 * The pin lives in `config/datasets.yaml` and is the single source of truth.
 * Until a dataset is pinned (sha256 empty), verification reports `unpinned`
 * rather than silently accepting whatever bytes are on disk.
 */
import * as fs from 'fs'
import * as crypto from 'crypto'
import * as path from 'path'
import { fileURLToPath } from 'url'
import yaml from 'js-yaml'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
export const DEFAULT_DATASETS_CONFIG = path.join(__dirname, '../config/datasets.yaml')

export interface DatasetMeta {
  /** Human-readable name, e.g. "LongMemEval-S". */
  name: string
  /** Source identifier, e.g. "hf:xiaowu0162/longmemeval". */
  source: string
  /** HuggingFace repo type, e.g. "dataset". */
  repo_type?: string
  /** Path of the file within the source repo. */
  file: string
  /** Path where the harness reads the corpus (repo-relative). */
  local: string
  /** Corpus file format / parser to use. Default 'longmemeval'. #12 */
  format?: 'longmemeval' | 'locomo'
  /** Pinned expected sha256 (64 hex chars), or null/'' when not yet pinned. */
  sha256: string | null
  /** License / citation note. */
  license: string
  /** Number of questions in the corpus. */
  n_questions: number
}

export interface DatasetsConfig {
  datasets: Record<string, DatasetMeta>
}

/** Lowercase hex sha256 of a file's bytes. */
export function sha256OfFile(filePath: string): string {
  return crypto.createHash('sha256').update(fs.readFileSync(filePath)).digest('hex')
}

/** True if a sha256 string is a real 64-char hex digest (i.e. a usable pin). */
export function isValidSha256(sha: string | null | undefined): boolean {
  return typeof sha === 'string' && /^[0-9a-f]{64}$/.test(sha.trim())
}

/** True if a dataset entry carries a usable pinned checksum. */
export function isPinned(meta: Pick<DatasetMeta, 'sha256'>): boolean {
  return isValidSha256(meta.sha256)
}

/** Parse and shallow-validate config/datasets.yaml. */
export function loadDatasets(configPath: string = DEFAULT_DATASETS_CONFIG): DatasetsConfig {
  const raw = yaml.load(fs.readFileSync(configPath, 'utf8'))
  if (!raw || typeof raw !== 'object' || !('datasets' in raw)) {
    throw new Error(`[corpus] ${configPath} is missing a top-level 'datasets:' map`)
  }
  const cfg = raw as DatasetsConfig
  for (const [key, meta] of Object.entries(cfg.datasets)) {
    for (const field of ['name', 'source', 'file', 'local'] as const) {
      if (!meta[field]) throw new Error(`[corpus] dataset '${key}' missing required field '${field}'`)
    }
  }
  return cfg
}

export type VerifyStatus = 'match' | 'mismatch' | 'unpinned' | 'missing'

export interface VerifyResult {
  status: VerifyStatus
  actual: string | null
  expected: string | null
}

/**
 * Verify a corpus file against an expected sha256.
 *   - 'missing'  : file does not exist
 *   - 'unpinned' : no valid expected checksum to compare against
 *   - 'match'    : actual === expected
 *   - 'mismatch' : actual !== expected (corrupt / partial / wrong file)
 */
export function verifyCorpus(filePath: string, expected: string | null | undefined): VerifyResult {
  if (!fs.existsSync(filePath)) return { status: 'missing', actual: null, expected: expected ?? null }
  const actual = sha256OfFile(filePath)
  if (!isValidSha256(expected)) return { status: 'unpinned', actual, expected: null }
  const exp = (expected as string).trim()
  return { status: actual === exp ? 'match' : 'mismatch', actual, expected: exp }
}
