/**
 * Adapter registry + committed-config hashing (#15).
 *
 * Every adapter ships a committed config file under benchmark/adapters/<name>/
 * config.yaml; its content sha256 is recorded in methodology.system.adapter_config
 * so a run is tied to the exact, reviewable configuration it used. External
 * adapters register their builders here in #16/#17.
 */
import * as fs from 'fs'
import * as path from 'path'
import { fileURLToPath } from 'url'
import { sha256OfFile } from '../corpus.js'

import type { MemorySystem } from './types.js'
import { makeMem0Adapter } from './mem0/adapter.js'

export type { MemorySystem, AdapterSession, AdapterHit, SearchResult, AdapterCapabilities, IngestOptions } from './types.js'
export { PlurAdapter } from './plur.js'
export { SubprocessRpc, SubprocessMemorySystem } from './subprocess.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

/** Non-PLUR adapter names selectable via --adapter. PLUR is built directly by
 *  the harness (it needs mode/granularity/embedder opts). External adapters are
 *  registered here; hosted ones (#17) are gated inside their builders. */
export const EXTERNAL_ADAPTERS: Record<string, () => MemorySystem> = {
  mem0: makeMem0Adapter,
}

/** Build a non-PLUR adapter by name. Throws on unknown names. */
export function getExternalAdapter(name: string): MemorySystem {
  const make = EXTERNAL_ADAPTERS[name]
  if (!make) throw new Error(`unknown adapter '${name}'. Known: plur, ${Object.keys(EXTERNAL_ADAPTERS).join(', ')}`)
  return make()
}

/** Path to an adapter's committed config file. */
export function adapterConfigPath(name: string): string {
  return path.join(__dirname, name, 'config.yaml')
}

/** sha256 of an adapter's committed config (null if it has none). */
export function adapterConfigHash(name: string): string | null {
  const p = adapterConfigPath(name)
  return fs.existsSync(p) ? sha256OfFile(p) : null
}
