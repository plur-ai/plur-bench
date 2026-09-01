/**
 * Versioned methodology metadata + run manifests (issue #7).
 *
 * Every result plur-bench produces must carry its full methodology, so any
 * number can be audited and any cross-system comparison checked for protocol
 * drift. This is the lesson of the Zep↔mem0 dispute, where scores diverged by
 * up to 25 pp purely from adapter/judge/protocol differences.
 *
 * - The full methodology block lives in the run manifest (`results/<run-id>/
 *   manifest.json`), the citable artifact.
 * - Each per-question checkpoint carries only `schema_version` and a compact
 *   `methodology_hash`, so a results directory that mixes protocols is detected
 *   and rejected on resume.
 */
import { z } from 'zod'
import * as crypto from 'crypto'
import * as os from 'os'
import { execSync } from 'child_process'
import * as fs from 'fs'
import { sha256OfFile } from './corpus.js'

export const METHODOLOGY_SCHEMA_VERSION = 1

export const DatasetBlock = z.object({
  name: z.string(),
  sha256: z.string().nullable(),
  source: z.string(),
  n_questions: z.number().int().nonnegative(),
})

export const ProtocolBlock = z.object({
  style: z.literal('per-question'),
  granularity: z.enum(['turn', 'chunk', 'session']),
  top_k: z.number().int().positive(),
  session_dedup: z.boolean(),
})

export const SystemBlock = z.object({
  name: z.string(),
  // bm25/hybrid/rerank are retrieval modes; full-context/no-memory are the
  // honest control baselines (#11) that do no retrieval.
  mode: z.enum(['bm25', 'hybrid', 'rerank', 'full-context', 'no-memory']),
  embedder: z.string().nullable(),
  reranker: z.string().nullable(),
  vendored_core_ref: z.string().nullable(),
  adapter_config: z.record(z.unknown()).default({}),
})

export const ScoringBlock = z.object({
  metric: z.string(),
  judge_model: z.string().nullable(),
  // Answer-generation model for llm_judge scoring (null for canonical_doc). #10
  answer_model: z.string().nullable().default(null),
  judge_prompt_sha256: z.string().nullable(),
  runs: z.number().int().positive(),
})

export const EnvironmentBlock = z.object({
  harness_git_sha: z.string().nullable(),
  node: z.string(),
  os: z.string(),
  hardware: z.string().nullable(),
  lockfile_sha256: z.string().nullable(),
})

export const ComparabilityBlock = z.object({
  // References an entry in the published-numbers registry (#8) once it exists;
  // until then a free string or null. A run either declares which published
  // number it is comparable to, or carries explicit caveats.
  target: z.string().nullable(),
  caveats: z.array(z.string()),
})

export const MethodologySchema = z.object({
  schema_version: z.literal(METHODOLOGY_SCHEMA_VERSION),
  dataset: DatasetBlock,
  protocol: ProtocolBlock,
  system: SystemBlock,
  scoring: ScoringBlock,
  environment: EnvironmentBlock,
  comparability: ComparabilityBlock,
})
export type Methodology = z.infer<typeof MethodologySchema>

export const CategoryStat = z.object({
  category: z.string(),
  n: z.number().int().nonnegative(),
  // null for control modes (full-context / no-memory): they do no retrieval,
  // so Recall@K is not applicable — distinct from a measured 0%. #11
  r_at_1: z.number().nullable(),
  r_at_5: z.number().nullable(),
  r_at_10: z.number().nullable(),
  avg_latency_ms: z.number(),
})
export type CategoryStat = z.infer<typeof CategoryStat>

export const AccuracyBlock = z.object({
  mean: z.number(),
  sd: z.number(),
  runs: z.number().int().positive(),
  per_run: z.array(z.number()),
})
export type AccuracyBlock = z.infer<typeof AccuracyBlock>

export const CostBlock = z.object({
  tokens_in: z.number().int().nonnegative(),
  tokens_out: z.number().int().nonnegative(),
})
export type CostBlock = z.infer<typeof CostBlock>

export const ManifestSchema = z.object({
  run_id: z.string(),
  generated_at: z.string(),
  methodology: MethodologySchema,
  methodology_hash: z.string(),
  stats: z.object({
    overall: CategoryStat,
    per_category: z.array(CategoryStat),
  }),
  // Present only for llm_judge runs; null for canonical_doc. #10
  accuracy: AccuracyBlock.nullable().default(null),
  cost: CostBlock.nullable().default(null),
  // false for hosted-adapter runs that need an API key to reproduce. #16/#17
  locally_reproducible: z.boolean().default(true),
})
export type Manifest = z.infer<typeof ManifestSchema>

export interface MethodologyInput {
  dataset: z.input<typeof DatasetBlock>
  protocol: z.input<typeof ProtocolBlock>
  system: z.input<typeof SystemBlock>
  scoring: z.input<typeof ScoringBlock>
  environment: z.input<typeof EnvironmentBlock>
  comparability?: z.input<typeof ComparabilityBlock>
}

/** Assemble and validate a methodology block, defaulting comparability. */
export function buildMethodology(input: MethodologyInput): Methodology {
  return MethodologySchema.parse({
    schema_version: METHODOLOGY_SCHEMA_VERSION,
    dataset: input.dataset,
    protocol: input.protocol,
    system: input.system,
    scoring: input.scoring,
    environment: input.environment,
    comparability: input.comparability ?? { target: null, caveats: [] },
  })
}

/** Throws if `obj` is not a schema-valid methodology block. */
export function validateMethodology(obj: unknown): Methodology {
  return MethodologySchema.parse(obj)
}

/** Throws if `obj` is not a schema-valid manifest. */
export function validateManifest(obj: unknown): Manifest {
  return ManifestSchema.parse(obj)
}

/** Deterministic JSON: object keys sorted recursively, so the same content
 *  always hashes identically regardless of property insertion order. */
function canonicalJSON(value: unknown): string {
  if (Array.isArray(value)) return '[' + value.map(canonicalJSON).join(',') + ']'
  if (value && typeof value === 'object') {
    const keys = Object.keys(value as Record<string, unknown>).sort()
    return '{' + keys.map(k => JSON.stringify(k) + ':' + canonicalJSON((value as Record<string, unknown>)[k])).join(',') + '}'
  }
  return JSON.stringify(value ?? null)
}

/**
 * The protocol-affecting subset of a methodology block — the fields that, if
 * different, make two runs NOT comparable. Deliberately excludes `environment`
 * (hardware/node/git differ per machine), `comparability`, and `scoring.runs`
 * (a count), so two machines running the same protocol get the same fingerprint.
 */
export function methodologyFingerprint(m: Methodology): Record<string, unknown> {
  return {
    dataset: { name: m.dataset.name, sha256: m.dataset.sha256 },
    protocol: m.protocol,
    system: {
      name: m.system.name,
      mode: m.system.mode,
      embedder: m.system.embedder,
      reranker: m.system.reranker,
      vendored_core_ref: m.system.vendored_core_ref,
      adapter_config: m.system.adapter_config,
    },
    scoring: {
      metric: m.scoring.metric,
      judge_model: m.scoring.judge_model,
      answer_model: m.scoring.answer_model,
      judge_prompt_sha256: m.scoring.judge_prompt_sha256,
    },
  }
}

/** Short (16-hex) fingerprint hash, stamped into each checkpoint to detect a
 *  results directory that mixes protocols. */
export function methodologyHash(m: Methodology): string {
  return crypto.createHash('sha256').update(canonicalJSON(methodologyFingerprint(m))).digest('hex').slice(0, 16)
}

/** Best-effort host/environment capture (impure: git, fs, os). */
export function collectEnvironment(opts: { repoRoot?: string; lockfilePath?: string } = {}): z.infer<typeof EnvironmentBlock> {
  let harness_git_sha: string | null = null
  try {
    harness_git_sha = execSync('git rev-parse HEAD', {
      cwd: opts.repoRoot,
      stdio: ['ignore', 'pipe', 'ignore'],
    }).toString().trim() || null
  } catch { /* not a git checkout */ }

  let lockfile_sha256: string | null = null
  try {
    if (opts.lockfilePath && fs.existsSync(opts.lockfilePath)) lockfile_sha256 = sha256OfFile(opts.lockfilePath)
  } catch { /* ignore */ }

  const cpus = os.cpus()
  const hardware = cpus.length ? `${cpus.length}x ${cpus[0].model} (${os.arch()})` : os.arch()

  return {
    harness_git_sha,
    node: process.version,
    os: `${os.platform()} ${os.release()}`,
    hardware,
    lockfile_sha256,
  }
}
