/**
 * Text chunker — splits a long piece of text into smaller overlapping slices
 * ("chunks") for retrieval.
 *
 * WHY THIS EXISTS
 * ---------------
 * To compare PLUR's LongMemEval numbers fairly against gbrain, both systems
 * have to break the conversation into search units of the *same size*. gbrain
 * indexes one markdown page per conversation session and then chops each page
 * into ~300-word slices with ~50 words of overlap between neighbours. This file
 * reproduces that slicing so our benchmark can index at the same granularity.
 *
 * Defaults match gbrain's `recursive.ts` (300-word chunks, 50-word overlap,
 * 6000-character hard cap). Clean-room implementation — same parameters, our
 * own code.
 *
 * The two ideas:
 *   - chunkSize: roughly how many words go in each slice.
 *   - overlap:   how many words from the end of one slice are repeated at the
 *                start of the next, so a sentence that straddles a boundary is
 *                not lost to either slice.
 *
 * INVARIANT: every word of the input appears in at least one chunk, in order
 * (nothing is dropped). Verified in chunker.test.ts.
 */

export interface ChunkOptions {
  /** Target words per chunk. Default 300 (matches gbrain). */
  chunkSize?: number
  /** Words of overlap carried into the next chunk. Default 50 (matches gbrain). */
  overlap?: number
  /** Hard character cap per chunk; oversized chunks are sliced down. Default 6000. */
  maxChars?: number
}

const DEFAULTS: Required<ChunkOptions> = { chunkSize: 300, overlap: 50, maxChars: 6000 }

/** Split text into sentences, keeping the terminating punctuation attached. */
function splitSentences(text: string): string[] {
  // Break after . ! ? (optionally followed by quotes/brackets) when whitespace
  // follows, and also on blank lines (paragraph breaks). Non-sentence text with
  // no terminators stays as one piece and is word-split later if too long.
  const parts = text
    .split(/(?<=[.!?][")\]]?)\s+|\n{2,}/)
    .map(s => s.trim())
    .filter(s => s.length > 0)
  return parts.length > 0 ? parts : [text.trim()].filter(Boolean)
}

function wordCount(s: string): number {
  const t = s.trim()
  return t.length === 0 ? 0 : t.split(/\s+/).length
}

/** Split one over-long unit into word windows of at most `size` words. */
function splitByWords(text: string, size: number): string[] {
  const words = text.trim().split(/\s+/)
  const out: string[] = []
  for (let i = 0; i < words.length; i += size) {
    out.push(words.slice(i, i + size).join(' '))
  }
  return out
}

/** Enforce the character cap by sliding-window slicing any oversized chunk. */
function capChars(chunks: string[], maxChars: number): string[] {
  const out: string[] = []
  for (const c of chunks) {
    if (c.length <= maxChars) { out.push(c); continue }
    for (let i = 0; i < c.length; i += maxChars) out.push(c.slice(i, i + maxChars))
  }
  return out
}

/**
 * Slice `text` into overlapping chunks.
 *
 * Greedy, sentence-aware: it packs whole sentences into a chunk until the word
 * budget is reached, then starts the next chunk by repeating the last few
 * sentences (up to `overlap` words) so context that crosses the seam survives.
 */
export function chunkText(text: string, options: ChunkOptions = {}): string[] {
  const { chunkSize, overlap, maxChars } = { ...DEFAULTS, ...options }
  const trimmed = (text ?? '').trim()
  if (!trimmed) return []

  const sentences = splitSentences(trimmed)
  const chunks: string[] = []

  let current: string[] = []       // sentences in the chunk being built
  let currentWords = 0

  const flush = () => {
    if (current.length === 0) return
    chunks.push(current.join(' '))
  }

  /** Build the overlap seed for the next chunk from the tail of `current`. */
  const overlapSeed = (): { sentences: string[]; words: number } => {
    if (overlap <= 0) return { sentences: [], words: 0 }
    const seed: string[] = []
    let w = 0
    for (let i = current.length - 1; i >= 0 && w < overlap; i--) {
      seed.unshift(current[i])
      w += wordCount(current[i])
    }
    return { sentences: seed, words: w }
  }

  for (const sentence of sentences) {
    const sw = wordCount(sentence)

    // A single sentence bigger than the budget: flush what we have, then emit
    // the giant sentence as its own word-split chunks.
    if (sw > chunkSize) {
      flush()
      for (const piece of splitByWords(sentence, chunkSize)) chunks.push(piece)
      current = []
      currentWords = 0
      continue
    }

    // Adding this sentence would overflow the budget → close the chunk and
    // start a new one seeded with the overlap tail.
    if (currentWords + sw > chunkSize && current.length > 0) {
      flush()
      const seed = overlapSeed()
      current = [...seed.sentences]
      currentWords = seed.words
    }

    current.push(sentence)
    currentWords += sw
  }
  flush()

  return capChars(chunks, maxChars)
}
