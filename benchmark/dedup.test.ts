/**
 * Tests for --dedup-sessions scoring (issue #6).
 * Run with: npm test
 *
 * Covers the pure dedupeSessions helper and the two invariants that make the
 * flag safe to publish against gbrain:
 *   - hit_1 never changes (top-ranked session is untouched)
 *   - hit_5 / hit_10 can only move upward (dedup never hides a session)
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { dedupeSessions, checkpointName, checkpointMatches } from './per-question.ts'
import type { Granularity } from './per-question.ts'

// Local re-implementation of the harness hit rule, so the test pins the
// observable scoring behaviour rather than the helper in isolation.
function hits(sessions: number[], canonical: Set<number>) {
  return {
    hit_1: sessions.length > 0 && canonical.has(sessions[0]),
    hit_5: sessions.slice(0, 5).some(s => canonical.has(s)),
    hit_10: sessions.slice(0, 10).some(s => canonical.has(s)),
  }
}

test('dedupeSessions keeps the first occurrence of each session, in rank order', () => {
  assert.deepEqual(dedupeSessions([3, 3, 5, 3, 7, 5, 1]), [3, 5, 7, 1])
})

test('dedupeSessions is a no-op when sessions are already distinct', () => {
  assert.deepEqual(dedupeSessions([1, 2, 3, 4, 5]), [1, 2, 3, 4, 5])
})

test('dedupeSessions handles empty input', () => {
  assert.deepEqual(dedupeSessions([]), [])
})

test('hit_1 is invariant under dedup', () => {
  // Top-ranked unit is session 4; dedup must not change which session is first.
  const ranked = [4, 4, 4, 2, 4, 9]
  const canonical = new Set([4])
  assert.equal(hits(ranked, canonical).hit_1, hits(dedupeSessions(ranked), canonical).hit_1)
  assert.equal(hits(dedupeSessions(ranked), canonical).hit_1, true)
})

test('dedup lifts hit_5 when one long session crowds out the answer session', () => {
  // Session 1 occupies the first five slots; the answer session (8) is rank 6.
  // Without dedup it misses top-5; with dedup it is the 2nd distinct session.
  const ranked = [1, 1, 1, 1, 1, 8]
  const canonical = new Set([8])
  assert.equal(hits(ranked, canonical).hit_5, false, 'raw top-5 should miss')
  assert.equal(hits(dedupeSessions(ranked), canonical).hit_5, true, 'dedup top-5 should hit')
})

test('dedup never lowers a hit (monotonic upward over many shapes)', () => {
  const canonical = new Set([2, 7])
  const cases: number[][] = [
    [2, 2, 2, 2, 2, 2],
    [1, 3, 4, 5, 6, 7],
    [7, 1, 1, 1, 1, 1, 2],
    [9, 9, 8, 8, 5, 5, 2, 7],
    [],
  ]
  for (const ranked of cases) {
    const raw = hits(ranked, canonical)
    const dd = hits(dedupeSessions(ranked), canonical)
    assert.ok(!(raw.hit_1 && !dd.hit_1), `hit_1 dropped for ${ranked}`)
    assert.ok(!(raw.hit_5 && !dd.hit_5), `hit_5 dropped for ${ranked}`)
    assert.ok(!(raw.hit_10 && !dd.hit_10), `hit_10 dropped for ${ranked}`)
  }
})

// --- checkpoint isolation: dedup and non-dedup runs must never collide ---

test('checkpointName: turn/no-dedup keeps the legacy <id>.json name', () => {
  assert.equal(checkpointName('q1', 'turn', false), 'q1.json')
})

test('checkpointName: granularity and dedup tokens compose in filename order', () => {
  assert.equal(checkpointName('q1', 'turn', true), 'q1.dedup.json')
  assert.equal(checkpointName('q1', 'chunk', false), 'q1.chunk.json')
  assert.equal(checkpointName('q1', 'chunk', true), 'q1.chunk.dedup.json')
  assert.equal(checkpointName('q1', 'session', true), 'q1.session.dedup.json')
})

test('checkpointMatches selects exactly its own variant and no other', () => {
  const variants: Array<[Granularity, boolean]> = [
    ['turn', false], ['turn', true],
    ['chunk', false], ['chunk', true],
    ['session', false], ['session', true],
  ]
  const names = variants.map(([g, d]) => checkpointName('q1', g, d))
  for (let i = 0; i < variants.length; i++) {
    const [g, d] = variants[i]
    for (let j = 0; j < names.length; j++) {
      assert.equal(
        checkpointMatches(names[j], g, d),
        i === j,
        `variant ${g}/${d} should match only ${names[i]}, not ${names[j]}`,
      )
    }
  }
})

test('checkpointMatches ignores non-checkpoint files', () => {
  assert.equal(checkpointMatches('q1.json.tmp', 'turn', false), false)
  assert.equal(checkpointMatches('notes.txt', 'turn', false), false)
})
