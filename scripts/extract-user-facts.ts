/**
 * Build the LLM caches that --user-facts and --query-rewrite read.
 *
 *   npx tsx scripts/extract-user-facts.ts facts   --corpus <json> --out results/llm-cache/facts-gpt-4o-mini.jsonl [--question-type T] [--limit N]
 *   npx tsx scripts/extract-user-facts.ts rewrite --corpus <json> --out results/llm-cache/rewrite-gpt-4o-mini.jsonl [--question-type T] [--limit N]
 *
 * facts:   key = haystack session id, value = string[]  (user messages only; see benchmark/user-facts.ts)
 * rewrite: key = question id,         value = string    (question text only)
 *
 * Resumable: keys already in --out are skipped. Needs OPENAI_API_KEY.
 * Env: EXTRACT_MODEL (default gpt-4o-mini), EXTRACT_CONCURRENCY (default 8).
 */
import fs from 'node:fs'
import path from 'node:path'
import {
  FACTS_PROMPT, REWRITE_PROMPT, userMessagesText, parseFacts, parseRewrite, loadJsonlCache,
} from '../benchmark/user-facts.js'
import type { LMEvalQuestion } from '../benchmark/per-question.js'

const MODEL = process.env.EXTRACT_MODEL ?? 'gpt-4o-mini'
const CONCURRENCY = Number(process.env.EXTRACT_CONCURRENCY ?? 8)

function arg(name: string): string | undefined {
  const i = process.argv.indexOf(name)
  return i > 0 ? process.argv[i + 1] : undefined
}

async function chat(system: string, user: string): Promise<{ text: string; inTok: number; outTok: number }> {
  const key = process.env.OPENAI_API_KEY
  if (!key) throw new Error('OPENAI_API_KEY is not set')
  for (let attempt = 0; ; attempt++) {
    const res = await fetch('https://api.openai.com/v1/chat/completions', {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: `Bearer ${key}` },
      body: JSON.stringify({
        model: MODEL, temperature: 0, response_format: { type: 'json_object' },
        messages: [{ role: 'system', content: system }, { role: 'user', content: user }],
      }),
    })
    if (res.ok) {
      const j = await res.json() as { choices: Array<{ message: { content: string } }>; usage?: { prompt_tokens: number; completion_tokens: number } }
      return { text: j.choices[0]?.message?.content ?? '', inTok: j.usage?.prompt_tokens ?? 0, outTok: j.usage?.completion_tokens ?? 0 }
    }
    const body = await res.text()
    // Out of credits is not a rate limit: retrying cannot help, so stop the whole run.
    if (body.includes('insufficient_quota') || body.includes('credit_balance_exhausted')) {
      console.error(`[extract] FATAL: the OpenAI account has no credits left (${res.status}); nothing more can be extracted until it is topped up`)
      process.exit(4)
    }
    if ((res.status === 429 || res.status >= 500) && attempt < 6) {
      const base = 1000 * 2 ** attempt
      await new Promise(r => setTimeout(r, base * (0.5 + Math.random())))
      continue
    }
    throw new Error(`OpenAI ${res.status}: ${body.slice(0, 300)}`)
  }
}

async function main() {
  const kind = process.argv[2]
  const corpus = arg('--corpus')
  const out = arg('--out')
  const qtype = arg('--question-type')
  const limit = arg('--limit') ? Number(arg('--limit')) : undefined
  if ((kind !== 'facts' && kind !== 'rewrite') || !corpus || !out) {
    console.error('usage: extract-user-facts.ts facts|rewrite --corpus <json> --out <jsonl> [--question-type T] [--limit N]')
    process.exit(1)
  }
  let qs = JSON.parse(fs.readFileSync(corpus, 'utf8')) as LMEvalQuestion[]
  if (qtype) qs = qs.filter(q => q.question_type === qtype)
  if (limit) qs = qs.slice(0, limit)

  const jobs: Array<{ key: string; input: string }> = []
  const queued = new Set<string>()
  if (kind === 'facts') {
    for (const q of qs) {
      q.haystack_session_ids.forEach((sid, i) => {
        if (queued.has(sid)) return
        queued.add(sid)
        jobs.push({ key: sid, input: userMessagesText(q.haystack_sessions[i]) })
      })
    }
  } else {
    for (const q of qs) jobs.push({ key: q.question_id, input: q.question })
  }

  fs.mkdirSync(path.dirname(out), { recursive: true })
  const done = loadJsonlCache<unknown>(out)
  const todo = jobs.filter(j => !done.has(j.key))
  console.log(`[extract] ${kind} model=${MODEL} jobs=${jobs.length} cached=${jobs.length - todo.length} todo=${todo.length}`)

  const sink = fs.createWriteStream(out, { flags: 'a' })
  let next = 0, finished = 0, inTok = 0, outTok = 0, failed = 0
  const t0 = Date.now()
  const worker = async () => {
    while (next < todo.length) {
      const job = todo[next++]
      let value: unknown
      if (kind === 'facts' && !job.input) {
        value = []
      } else {
        try {
          const r = await chat(kind === 'facts' ? FACTS_PROMPT : REWRITE_PROMPT, job.input)
          inTok += r.inTok; outTok += r.outTok
          value = kind === 'facts' ? parseFacts(r.text) : parseRewrite(r.text)
          if (kind === 'rewrite' && value === null) { failed++; continue }
        } catch (e) {
          failed++
          console.error(`[extract] ${job.key}: ${(e as Error).message}`)
          continue
        }
      }
      sink.write(JSON.stringify({ key: job.key, value }) + '\n')
      if (++finished % 200 === 0) {
        console.log(`[extract] ${finished}/${todo.length} in=${inTok} out=${outTok} ${Math.round((Date.now() - t0) / 1000)}s`)
      }
    }
  }
  await Promise.all(Array.from({ length: CONCURRENCY }, worker))
  await new Promise<void>(r => sink.end(r))
  console.log(`[extract] done ${finished}/${todo.length} failed=${failed} tokens in=${inTok} out=${outTok}`)
  if (failed) process.exit(3)
}

main().catch(e => { console.error(e); process.exit(1) })
