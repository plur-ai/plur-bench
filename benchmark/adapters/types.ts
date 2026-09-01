/**
 * MemorySystem adapter interface (#15) — see docs/lane-b-adapters.md.
 *
 * A memory system is something you load a conversation into and then query.
 * Keeping roles and timestamps as typed, first-class inputs (not buried in text
 * formatting) is deliberate: mis-mapping them was the #1 cause of the Zep↔mem0
 * dispute. Returning `session` per hit lets the existing canonical_doc R@K
 * scorer work unchanged across every adapter.
 */

/** One conversation session fed to a memory system. */
export interface AdapterSession {
  /** 1-based session number (maps to LMEval haystack_session_ids). */
  index: number
  /** Turns in order; role/speaker preserved. */
  turns: Array<{ role: string; content: string }>
  /** ISO timestamp for the session, if the dataset provides one. Goes in the
   *  system's dedicated field — never concatenated into the text. */
  timestamp?: string | null
}

/** A retrieved unit + its score, plus which session it came from. */
export interface AdapterHit {
  /** Verbatim text of the retrieved unit (for the answer/context stage). */
  text: string
  /** 1-based session number this unit belongs to (for R@K scoring). */
  session: number
  /** System-native relevance score; ordering matters, scale is opaque. */
  score: number
}

export interface SearchResult {
  hits: AdapterHit[]
  tokens_in?: number
  tokens_out?: number
}

/** Static description of what a system can do — drives fair scoring. */
export interface AdapterCapabilities {
  timestamps: boolean
  roles: boolean
  /** Fully local — no network / no API key. */
  local: boolean
  /** Same input → same output (no sampling in retrieval). */
  deterministic: boolean
  /** Implements `answer` (bundles generation); else the harness answer model is used. */
  bundledAnswer: boolean
}

export interface IngestOptions {
  /** Maps dataset roles to the system's expected speaker labels. */
  roleMap?: Record<string, string>
  /** Pass timestamps (only meaningful if capabilities.timestamps). */
  timestamps?: boolean
}

export interface MemorySystem {
  readonly name: string
  /** Version of the underlying system (recorded in the manifest). */
  readonly version: string
  readonly capabilities: AdapterCapabilities

  /** Load one question's haystack and index it. */
  ingest(sessions: AdapterSession[], opts?: IngestOptions): Promise<void>
  /** Retrieve the top-k units for a query. */
  search(query: string, k: number): Promise<SearchResult>
  /** Optional: systems that bundle generation answer here. */
  answer?(query: string, context: string): Promise<{ answer: string; tokens_in?: number; tokens_out?: number }>
  /** Free per-question state. */
  reset(): Promise<void>
  /** Tear down any held resources (e.g. a subprocess) at end of run. Optional. */
  close?(): void | Promise<void>
}
