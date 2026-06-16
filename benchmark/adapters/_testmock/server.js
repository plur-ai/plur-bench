#!/usr/bin/env node
/**
 * Dependency-free mock memory server for adapter tests (#16). Implements the
 * JSON-RPC contract from docs/lane-b-adapters.md so SubprocessRpc /
 * SubprocessMemorySystem can be exercised offline — no Python, no external deps,
 * no API keys. Retrieval is a deterministic word-overlap rank.
 */
import readline from 'node:readline'

let sessions = [] // [{ index, text }]

function handle(method, params) {
  if (method === 'ingest') {
    sessions = (params.sessions ?? []).map(s => ({
      index: s.index,
      text: (s.turns ?? []).map(t => `${t.role}: ${t.content}`).join('\n'),
    }))
    return null
  }
  if (method === 'search') {
    const q = String(params.query ?? '').toLowerCase().match(/[a-z0-9]+/g) ?? []
    const qset = new Set(q)
    const scored = sessions.map(s => {
      const words = s.text.toLowerCase().match(/[a-z0-9]+/g) ?? []
      const overlap = words.filter(w => qset.has(w)).length
      return { text: s.text, session: s.index, score: overlap }
    })
    scored.sort((a, b) => b.score - a.score || a.session - b.session)
    return { hits: scored.slice(0, params.k ?? 10), tokens_in: 0, tokens_out: 0 }
  }
  if (method === 'answer') {
    return { answer: sessions[0]?.text ?? '', tokens_in: 0, tokens_out: 0 }
  }
  if (method === 'reset') {
    sessions = []
    return null
  }
  throw new Error(`unknown method: ${method}`)
}

const rl = readline.createInterface({ input: process.stdin })
rl.on('line', line => {
  const t = line.trim()
  if (!t) return
  try {
    const { method, params } = JSON.parse(t)
    const result = handle(method, params ?? {})
    process.stdout.write(JSON.stringify({ ok: true, result }) + '\n')
  } catch (e) {
    process.stdout.write(JSON.stringify({ ok: false, error: String(e && e.message ? e.message : e) }) + '\n')
  }
})
