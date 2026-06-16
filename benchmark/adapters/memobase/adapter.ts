/**
 * Memobase adapter (#17) — memodb-io/memobase. Lower priority; publishes LOCOMO
 * category numbers, so useful for a LOCOMO cross-check. Needs a Memobase server
 * (docker-compose `memobase`). Gated.
 */
import * as path from 'path'
import { fileURLToPath } from 'url'
import { pythonMemorySystem } from '../subprocess.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export const makeMemobaseAdapter = () =>
  pythonMemorySystem({
    name: 'memobase',
    capabilities: { timestamps: true, roles: true, local: true, deterministic: false, bundledAnswer: false },
    serverPath: path.join(__dirname, 'server.py'),
  })
