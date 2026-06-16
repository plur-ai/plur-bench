/**
 * LangMem adapter (#17) — langchain-ai/langmem (MIT). Lower priority: no
 * first-party benchmark, so it exists for coverage. No infra service. Gated.
 */
import * as path from 'path'
import { fileURLToPath } from 'url'
import { pythonMemorySystem } from '../subprocess.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export const makeLangmemAdapter = () =>
  pythonMemorySystem({
    name: 'langmem',
    capabilities: { timestamps: false, roles: true, local: true, deterministic: false, bundledAnswer: false },
    serverPath: path.join(__dirname, 'server.py'),
  })
