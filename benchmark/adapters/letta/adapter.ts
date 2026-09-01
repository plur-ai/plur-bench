/**
 * Letta adapter (#17) — agentic memory (letta-ai/letta, Apache 2.0). Letta
 * *bundles answer generation* (it is an agent), so it implements `answer` and is
 * scored on its own output; their leaderboard uses a SimpleQA-style judge, which
 * our llm_judge prompt approximates. Needs a Letta server (docker-compose `letta`).
 */
import * as path from 'path'
import { fileURLToPath } from 'url'
import { pythonMemorySystem } from '../subprocess.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export const makeLettaAdapter = () =>
  pythonMemorySystem({
    name: 'letta',
    capabilities: { timestamps: true, roles: true, local: true, deterministic: false, bundledAnswer: true },
    serverPath: path.join(__dirname, 'server.py'),
  })
