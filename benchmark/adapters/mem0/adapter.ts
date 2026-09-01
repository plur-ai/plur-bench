/**
 * mem0 OSS adapter (#16) — runs the *local* mem0.Memory in a Python subprocess
 * speaking the JSON-RPC contract. Config: benchmark/adapters/mem0/config.yaml.
 *
 * Gated: if the Python env lacks `mem0ai` (or python3), the first RPC call fails
 * with the subprocess's stderr surfaced (e.g. "ModuleNotFoundError: mem0") — the
 * same posture as a missing API key. No test/CI path constructs this.
 */
import * as path from 'path'
import { fileURLToPath } from 'url'
import { SubprocessMemorySystem } from '../subprocess.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export function makeMem0Adapter(): SubprocessMemorySystem {
  const python = process.env.PLUR_PYTHON?.trim() || 'python3'
  return new SubprocessMemorySystem({
    name: 'mem0',
    version: process.env.MEM0_VERSION?.trim() || 'oss',
    capabilities: {
      timestamps: true,    // passed in metadata.timestamp
      roles: true,         // each turn added as a role-tagged message
      local: true,         // OSS Memory, not the hosted client → locally reproducible
      deterministic: false, // mem0 distils memories via an LLM
      bundledAnswer: false, // retrieval only; harness answer model used for llm_judge
    },
    command: [python, path.join(__dirname, 'server.py')],
  })
}
