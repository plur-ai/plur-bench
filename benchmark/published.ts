/**
 * Published-numbers registry (#8): load + validate config/published-numbers.yaml.
 *
 * Third-party results are kept here, with full protocol metadata and source
 * URLs, so the report generator can render them as reference rows without anyone
 * hand-typing a comparison number.
 */
import * as fs from 'fs'
import * as path from 'path'
import { fileURLToPath } from 'url'
import { z } from 'zod'
import yaml from 'js-yaml'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
export const DEFAULT_PUBLISHED_PATH = path.join(__dirname, '../config/published-numbers.yaml')

export const Metric = z.enum(['r_at_1', 'r_at_5', 'r_at_10', 'r_at_15', 'accuracy', 'locomo_j'])
export type Metric = z.infer<typeof Metric>

/** The two non-comparable metric families. R@K is retrieval; accuracy/locomo_j
 *  are end-to-end answer correctness. */
export function metricFamily(metric: Metric): 'retrieval' | 'accuracy' {
  return metric.startsWith('r_at_') ? 'retrieval' : 'accuracy'
}

export const PublishedEntry = z.object({
  id: z.string(),
  system: z.string(),
  dataset: z.string(),
  metric: Metric,
  unit: z.enum(['percent', 'locomo_j']),
  value: z.number(),
  protocol: z.object({
    granularity: z.enum(['turn', 'chunk', 'session']).nullable().default(null),
    top_k: z.number().int().positive().nullable().default(null),
    embedder: z.string().nullable().default(null),
    judge_model: z.string().nullable().default(null),
    notes: z.string().default(''),
  }),
  source: z.string(),
  date: z.string(),
  verified: z.boolean(),
  caveats: z.array(z.string()).default([]),
})
export type PublishedEntry = z.infer<typeof PublishedEntry>

export const PublishedRegistry = z.object({ published: z.array(PublishedEntry) })
export type PublishedRegistry = z.infer<typeof PublishedRegistry>

/** Parse + validate the registry; throws on a duplicate id or a missing source. */
export function loadPublished(registryPath: string = DEFAULT_PUBLISHED_PATH): PublishedRegistry {
  const reg = PublishedRegistry.parse(yaml.load(fs.readFileSync(registryPath, 'utf8')))
  const ids = new Set<string>()
  for (const e of reg.published) {
    if (ids.has(e.id)) throw new Error(`[published] duplicate id '${e.id}'`)
    ids.add(e.id)
    if (!e.source.trim()) throw new Error(`[published] entry '${e.id}' has no source`)
  }
  return reg
}

/** Look up an entry by id (null if absent). */
export function findEntry(reg: PublishedRegistry, id: string): PublishedEntry | null {
  return reg.published.find(e => e.id === id) ?? null
}
