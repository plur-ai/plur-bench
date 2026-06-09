/**
 * Tests for the text chunker. Run with: npm test  (uses Node's built-in runner)
 *
 * The important guarantee we check: chunking never loses or reorders words.
 * "Stitching" the chunks back together (removing the overlap between
 * neighbours) must reproduce the original word sequence exactly.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { chunkText } from './chunker.ts'

const words = (s: string): string[] => s.trim().split(/\s+/).filter(Boolean)

/** Reverse the chunking: drop the overlap between neighbours and concatenate. */
function stitch(chunks: string[]): string[] {
  if (chunks.length === 0) return []
  let acc = words(chunks[0])
  for (let i = 1; i < chunks.length; i++) {
    const next = words(chunks[i])
    let k = 0
    const max = Math.min(acc.length, next.length)
    for (let t = max; t > 0; t--) {
      let eq = true
      for (let j = 0; j < t; j++) {
        if (acc[acc.length - t + j] !== next[j]) { eq = false; break }
      }
      if (eq) { k = t; break }
    }
    acc = acc.concat(next.slice(k))
  }
  return acc
}

const lorem = (n: number): string =>
  Array.from({ length: n }, (_, i) => `word${i}.`).join(' ')

test('empty / whitespace input yields no chunks', () => {
  assert.deepEqual(chunkText(''), [])
  assert.deepEqual(chunkText('   \n  '), [])
})

test('short text (under the budget) is a single chunk', () => {
  const text = 'This is a short sentence. And another one.'
  const chunks = chunkText(text, { chunkSize: 300 })
  assert.equal(chunks.length, 1)
  assert.deepEqual(words(chunks[0]), words(text))
})

test('long text splits into multiple chunks, each within the word budget', () => {
  const text = lorem(1000)
  const chunkSize = 300
  const chunks = chunkText(text, { chunkSize, overlap: 50 })
  assert.ok(chunks.length >= 3, `expected >=3 chunks, got ${chunks.length}`)
  for (const c of chunks) {
    assert.ok(words(c).length <= chunkSize, `chunk over budget: ${words(c).length}`)
  }
})

test('no words are lost or reordered (stitching reproduces the original)', () => {
  const text = lorem(1000)
  const chunks = chunkText(text, { chunkSize: 300, overlap: 50 })
  assert.deepEqual(stitch(chunks), words(text))
})

test('neighbouring chunks actually overlap', () => {
  const text = lorem(1000)
  const chunks = chunkText(text, { chunkSize: 300, overlap: 50 })
  // The first chunk's tail must reappear at the start of the second chunk.
  const a = words(chunks[0])
  const b = words(chunks[1])
  const overlap = a.filter((w, i) => i >= a.length - 50).some(w => b.includes(w))
  assert.ok(overlap, 'expected overlap between chunk 0 and chunk 1')
})

test('a single over-long sentence is word-split, still lossless', () => {
  const giant = Array.from({ length: 700 }, (_, i) => `tok${i}`).join(' ') + '.'
  const chunks = chunkText(giant, { chunkSize: 300, overlap: 50 })
  assert.ok(chunks.length >= 3)
  for (const c of chunks) assert.ok(words(c).length <= 300)
  assert.deepEqual(stitch(chunks), words(giant))
})

test('character cap is enforced', () => {
  const huge = 'x'.repeat(15000) // one giant token, no whitespace
  const chunks = chunkText(huge, { maxChars: 6000 })
  assert.equal(chunks.length, 3)
  for (const c of chunks) assert.ok(c.length <= 6000)
})
