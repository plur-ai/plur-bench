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

export type { MemorySystem, AdapterSession, AdapterHit, SearchResult, AdapterCapabilities, IngestOptions } from './types.js'
export { PlurAdapter } from './plur.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

/** Path to an adapter's committed config file. */
export function adapterConfigPath(name: string): string {
  return path.join(__dirname, name, 'config.yaml')
}

/** sha256 of an adapter's committed config (null if it has none). */
export function adapterConfigHash(name: string): string | null {
  const p = adapterConfigPath(name)
  return fs.existsSync(p) ? sha256OfFile(p) : null
}
