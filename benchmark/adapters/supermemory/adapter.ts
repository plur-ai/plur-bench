/**
 * Supermemory adapter (#17) — HOSTED, disabled by default. Activates only when
 * SUPERMEMORY_API_KEY is set; runs are flagged locally_reproducible:false.
 * Supermemory publishes both retrieval R@K and accuracy on LongMemEval.
 */
import * as path from 'path'
import { fileURLToPath } from 'url'
import { pythonMemorySystem } from '../subprocess.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export const makeSupermemoryAdapter = () =>
  pythonMemorySystem({
    name: 'supermemory',
    requireEnv: 'SUPERMEMORY_API_KEY',
    capabilities: { timestamps: false, roles: true, local: false, deterministic: false, bundledAnswer: false },
    serverPath: path.join(__dirname, 'server.py'),
  })
