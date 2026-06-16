/**
 * Zep Cloud adapter (#17) — HOSTED, disabled by default. Activates only when
 * ZEP_API_KEY is set; runs are flagged locally_reproducible:false. Lets us
 * compare against Zep's own cloud (the disputed LongMemEval/LOCOMO numbers) when
 * a user opts in with a key.
 */
import * as path from 'path'
import { fileURLToPath } from 'url'
import { pythonMemorySystem } from '../subprocess.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export const makeZepCloudAdapter = () =>
  pythonMemorySystem({
    name: 'zep-cloud',
    requireEnv: 'ZEP_API_KEY',
    capabilities: { timestamps: true, roles: true, local: false, deterministic: false, bundledAnswer: false },
    serverPath: path.join(__dirname, 'server.py'),
  })
