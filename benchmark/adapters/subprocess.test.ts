/**
 * Subprocess JSON-RPC + SubprocessMemorySystem tests (#16). Exercises the
 * transport and the adapter wiring against a dependency-free Node mock server
 * (benchmark/adapters/_testmock/server.js) — no Python, no external deps, no
 * keys. The real mem0/Graphiti/Letta adapters use the identical transport.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import * as path from 'path'
import { fileURLToPath } from 'url'
import { SubprocessMemorySystem, SubprocessRpc } from './subprocess.ts'
import type { AdapterSession } from './types.ts'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const MOCK = [process.execPath, path.join(__dirname, '_testmock/server.js')]
const CAPS = { timestamps: true, roles: true, local: true, deterministic: true, bundledAnswer: true }

const SESSIONS: AdapterSession[] = [
  { index: 1, turns: [{ role: 'user', content: 'My dog is a Labrador named Biscuit.' }] },
  { index: 2, turns: [{ role: 'user', content: 'The weather today is cold.' }] },
  { index: 3, turns: [{ role: 'user', content: 'I moved to Lisbon for work.' }] },
]

function sys() {
  return new SubprocessMemorySystem({ name: 'mock', version: 't', capabilities: CAPS, command: MOCK })
}

test('ingest + search over the JSON-RPC contract returns session-tagged hits, ranked', async () => {
  const m = sys()
  try {
    await m.ingest(SESSIONS)
    const { hits } = await m.search('what breed is my dog', 5)
    assert.ok(hits.length > 0)
    assert.equal(hits[0].session, 1) // the dog session has the most query-word overlap
    for (let i = 1; i < hits.length; i++) assert.ok(hits[i].score <= hits[i - 1].score)
  } finally { m.close() }
})

test('reset clears the store across the boundary', async () => {
  const m = sys()
  try {
    await m.ingest(SESSIONS)
    await m.reset()
    const { hits } = await m.search('dog', 5)
    assert.equal(hits.length, 0)
  } finally { m.close() }
})

test('answer round-trips', async () => {
  const m = sys()
  try {
    await m.ingest(SESSIONS)
    const a = await m.answer!('q', 'ctx')
    assert.match(a.answer, /Biscuit/)
  } finally { m.close() }
})

test('an adapter error (unknown method) rejects with the server message', async () => {
  const rpc = new SubprocessRpc(MOCK)
  try {
    await assert.rejects(rpc.call('bogus', {}), /unknown method/)
  } finally { rpc.close() }
})

test('a failed spawn rejects with a clear error', async () => {
  const rpc = new SubprocessRpc(['definitely-not-a-real-binary-xyz'])
  await assert.rejects(rpc.call('search', { query: 'x', k: 1 }), /subprocess/)
})
