/**
 * Adapter registry tests (#16/#17). Offline: builders construct without spawning
 * (the subprocess starts on the first RPC call), hosted adapters gate on their
 * API key, and capabilities flag local vs hosted correctly. No Python, no keys.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { EXTERNAL_ADAPTERS, getExternalAdapter, adapterConfigHash } from './index.ts'

const LOCAL = ['mem0', 'graphiti', 'letta', 'langmem', 'memobase']
const HOSTED = [
  { name: 'zep-cloud', key: 'ZEP_API_KEY' },
  { name: 'supermemory', key: 'SUPERMEMORY_API_KEY' },
]

test('registry lists the expected adapters', () => {
  for (const n of [...LOCAL, ...HOSTED.map(h => h.name)]) {
    assert.ok(n in EXTERNAL_ADAPTERS, `${n} registered`)
  }
})

test('unknown adapter name throws with the known list', () => {
  assert.throws(() => getExternalAdapter('nope'), /unknown adapter 'nope'/)
})

test('local OSS adapters build, are local, and have a committed config hash', () => {
  for (const name of LOCAL) {
    const a = getExternalAdapter(name)
    assert.equal(a.name, name)
    assert.equal(a.capabilities.local, true, `${name} is local`)
    assert.match(adapterConfigHash(name) ?? '', /^[0-9a-f]{64}$/, `${name} has a config hash`)
    a.close?.()
  }
})

test('letta bundles its own answer; mem0 does not', () => {
  assert.equal(getExternalAdapter('letta').capabilities.bundledAnswer, true)
  assert.equal(getExternalAdapter('mem0').capabilities.bundledAnswer, false)
})

test('hosted adapters are disabled without their API key, enabled with it (local=false)', () => {
  for (const { name, key } of HOSTED) {
    const had = process.env[key]
    delete process.env[key]
    assert.throws(() => getExternalAdapter(name), new RegExp(`requires ${key}`), `${name} gated without key`)
    process.env[key] = 'test-key'
    try {
      const a = getExternalAdapter(name)
      assert.equal(a.capabilities.local, false, `${name} is hosted`)
      a.close?.()
    } finally {
      if (had === undefined) delete process.env[key]
      else process.env[key] = had
    }
  }
})

test('every adapter ships a committed config with a hash', () => {
  for (const name of [...LOCAL, ...HOSTED.map(h => h.name)]) {
    assert.match(adapterConfigHash(name) ?? '', /^[0-9a-f]{64}$/, `${name} config present`)
  }
})
