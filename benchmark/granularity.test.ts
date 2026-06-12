/**
 * Tests for the --granularity slicing in buildEngrams.
 * Run with: npm test
 *
 * Confirms the three modes produce the expected number of search units and
 * that each unit is correctly tagged with the session it came from (which is
 * what scoring checks against the answer sessions).
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { buildEngrams } from './per-question.ts'

const longTurn = (n: number): string =>
  Array.from({ length: n }, (_, i) => `word${i}.`).join(' ')

// 2 sessions: session 1 has 2 short messages (+ one empty, which must be
// skipped); session 2 has one very long message that will need chunking.
const q = {
  question_id: 'q1',
  haystack_sessions: [
    [
      { role: 'user', content: 'hello there how are you' },
      { role: 'assistant', content: 'I am fine thanks' },
      { role: 'user', content: '   ' }, // empty -> skipped
    ],
    [{ role: 'user', content: longTurn(800) }],
  ],
}

test('turn granularity = one unit per non-empty message', () => {
  const { engrams, engramSession } = buildEngrams(q, 'turn')
  assert.equal(engrams.length, 3) // 2 from session 1 + 1 from session 2
  assert.deepEqual(engramSession, [1, 1, 2])
})

test('session granularity = one unit per session', () => {
  const { engrams, engramSession } = buildEngrams(q, 'session')
  assert.equal(engrams.length, 2)
  assert.deepEqual(engramSession, [1, 2])
})

test('chunk granularity = several units, correctly tagged + within budget', () => {
  const { engrams, engramSession } = buildEngrams(q, 'chunk')
  assert.ok(engrams.length >= 4, `expected >=4 chunks, got ${engrams.length}`)
  // First unit is the short session-1 page; the rest are session-2 chunks.
  assert.equal(engramSession[0], 1)
  assert.ok(engramSession.slice(1).every(s => s === 2), 'session-2 chunks mis-tagged')
  for (const e of engrams) {
    const words = (e.statement ?? '').trim().split(/\s+/).filter(Boolean).length
    assert.ok(words <= 300, `chunk over the 300-word budget: ${words}`)
  }
})
