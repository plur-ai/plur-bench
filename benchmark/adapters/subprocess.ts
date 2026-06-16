/**
 * Subprocess JSON-RPC transport for external (Python) memory systems (#16),
 * per the process-boundary decision in docs/lane-b-adapters.md.
 *
 * Spawns one subprocess per adapter and speaks newline-delimited JSON over
 * stdio: one request object per line in, one response object per line out:
 *   → {"method":"ingest","params":{...}}
 *   ← {"ok":true}                              | {"ok":false,"error":"..."}
 *   → {"method":"search","params":{"query":"...","k":30}}
 *   ← {"ok":true,"result":{"hits":[...],"tokens_in":N}}
 *
 * Language-agnostic (the mock server used in tests is Node; the real adapters
 * spawn Python), crash-isolated, and trivially mockable — so tests/CI stay
 * keyless and free of the heavy external deps.
 */
import { spawn, type ChildProcessWithoutNullStreams } from 'child_process'
import type { AdapterSession, AdapterHit, SearchResult, MemorySystem, AdapterCapabilities, IngestOptions } from './types.js'

const DEFAULT_TIMEOUT_MS = 120_000

/** Minimal newline-delimited JSON-RPC client over a child process's stdio. */
export class SubprocessRpc {
  private proc: ChildProcessWithoutNullStreams | null = null
  private buf = ''
  private queue: Array<{ resolve: (v: unknown) => void; reject: (e: Error) => void; timer: NodeJS.Timeout }> = []
  private deadError: Error | null = null
  private command: string[]
  private opts: { cwd?: string; env?: NodeJS.ProcessEnv }

  constructor(command: string[], opts: { cwd?: string; env?: NodeJS.ProcessEnv } = {}) {
    // Lazy: the subprocess is not spawned until the first call(). Constructing an
    // adapter (e.g. for the registry) therefore starts no process.
    this.command = command
    this.opts = opts
  }

  private ensure(): void {
    if (this.proc) return
    this.proc = spawn(this.command[0], this.command.slice(1), {
      cwd: this.opts.cwd,
      env: this.opts.env ?? process.env,
      stdio: ['pipe', 'pipe', 'pipe'],
    }) as ChildProcessWithoutNullStreams
    let stderr = ''
    this.proc.stderr.on('data', d => { stderr += d.toString() })
    this.proc.stdout.on('data', d => this.onData(d.toString()))
    this.proc.on('error', e => this.die(new Error(`subprocess failed to start: ${e.message}`)))
    this.proc.on('exit', code => {
      if (code !== 0 && code !== null) this.die(new Error(`subprocess exited with code ${code}${stderr ? ` — ${stderr.slice(-400)}` : ''}`))
      else this.die(new Error('subprocess closed'))
    })
  }

  private die(err: Error): void {
    this.deadError = err
    while (this.queue.length) {
      const p = this.queue.shift()!
      clearTimeout(p.timer)
      p.reject(err)
    }
  }

  private onData(chunk: string): void {
    this.buf += chunk
    let nl: number
    while ((nl = this.buf.indexOf('\n')) >= 0) {
      const line = this.buf.slice(0, nl).trim()
      this.buf = this.buf.slice(nl + 1)
      if (!line) continue
      const pending = this.queue.shift()
      if (!pending) continue
      clearTimeout(pending.timer)
      try {
        const msg = JSON.parse(line) as { ok?: boolean; result?: unknown; error?: string }
        if (msg.ok === false) pending.reject(new Error(msg.error ?? 'adapter error'))
        else pending.resolve(msg.result ?? null)
      } catch (e) {
        pending.reject(new Error(`bad JSON-RPC response: ${(e as Error).message}`))
      }
    }
  }

  call(method: string, params: unknown, timeoutMs = DEFAULT_TIMEOUT_MS): Promise<unknown> {
    if (this.deadError) return Promise.reject(this.deadError)
    try { this.ensure() } catch (e) { return Promise.reject(e as Error) }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`subprocess call '${method}' timed out after ${timeoutMs}ms`)), timeoutMs)
      this.queue.push({ resolve, reject, timer })
      this.proc!.stdin.write(JSON.stringify({ method, params }) + '\n')
    })
  }

  close(): void {
    if (!this.proc) return
    try { this.proc.stdin.end() } catch { /* ignore */ }
    try { this.proc.kill() } catch { /* ignore */ }
  }
}

export interface SubprocessAdapterSpec {
  name: string
  version: string
  capabilities: AdapterCapabilities
  /** Command to spawn the server, e.g. ['python3', '.../server.py'] or ['node', mock]. */
  command: string[]
  cwd?: string
  env?: NodeJS.ProcessEnv
}

/**
 * A MemorySystem backed by a subprocess speaking the JSON-RPC contract. Reused
 * by every external adapter (mem0 in #16; Graphiti/Letta/… in #17) — only the
 * spec (command, capabilities, config) differs.
 */
export class SubprocessMemorySystem implements MemorySystem {
  readonly name: string
  readonly version: string
  readonly capabilities: AdapterCapabilities
  private rpc: SubprocessRpc

  constructor(spec: SubprocessAdapterSpec) {
    this.name = spec.name
    this.version = spec.version
    this.capabilities = spec.capabilities
    this.rpc = new SubprocessRpc(spec.command, { cwd: spec.cwd, env: spec.env })
  }

  async ingest(sessions: AdapterSession[], opts: IngestOptions = {}): Promise<void> {
    await this.rpc.call('ingest', { sessions, opts })
  }

  async search(query: string, k: number): Promise<SearchResult> {
    const r = (await this.rpc.call('search', { query, k })) as { hits?: AdapterHit[]; tokens_in?: number; tokens_out?: number } | null
    return { hits: r?.hits ?? [], tokens_in: r?.tokens_in, tokens_out: r?.tokens_out }
  }

  async answer(query: string, context: string): Promise<{ answer: string; tokens_in?: number; tokens_out?: number }> {
    const r = (await this.rpc.call('answer', { query, context })) as { answer?: string; tokens_in?: number; tokens_out?: number } | null
    return { answer: r?.answer ?? '', tokens_in: r?.tokens_in, tokens_out: r?.tokens_out }
  }

  async reset(): Promise<void> {
    await this.rpc.call('reset', {})
  }

  /** Tear down the subprocess (call once the run is done). */
  close(): void {
    this.rpc.close()
  }
}

/**
 * Convenience builder for a Python-backed adapter (#17). `requireEnv` gates
 * hosted adapters: if the env key is absent the builder throws a clear message
 * (the disabled-by-default posture) rather than spawning. The server is never
 * spawned until the first RPC call.
 */
export function pythonMemorySystem(spec: {
  name: string
  version?: string
  capabilities: AdapterCapabilities
  serverPath: string
  requireEnv?: string
}): SubprocessMemorySystem {
  if (spec.requireEnv && !process.env[spec.requireEnv]?.trim()) {
    throw new Error(
      `${spec.name} adapter is disabled by default — it requires ${spec.requireEnv}. ` +
      `Set the key to enable it; hosted runs are flagged locally_reproducible:false.`,
    )
  }
  const python = process.env.PLUR_PYTHON?.trim() || 'python3'
  return new SubprocessMemorySystem({
    name: spec.name,
    version: process.env[`${spec.name.toUpperCase().replace(/-/g, '_')}_VERSION`]?.trim() || spec.version || 'oss',
    capabilities: spec.capabilities,
    command: [python, spec.serverPath],
  })
}
