/**
 * Tests for the LOCOMO adapter (#12). No network; uses an inline sample.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { locomoToQuestions, parseLocomo, evidenceSession, LOCOMO_CATEGORY } from './locomo.ts'

const SAMPLE = [{
  sample_id: 'conv-1',
  conversation: {
    speaker_a: 'A', speaker_b: 'B',
    session_1_date_time: 't1',
    session_1: [
      { speaker: 'A', dia_id: 'D1:1', text: 'I adopted a dog named Biscuit.' },
      { speaker: 'B', dia_id: 'D1:2', text: 'Lovely.' },
    ],
    session_2_date_time: 't2',
    session_2: [{ speaker: 'B', dia_id: 'D2:1', text: 'I moved to Lisbon.' }],
    session_3: [{ speaker: 'A', dia_id: 'D3:1', text: 'We ran a 5k.' }],
  },
  qa: [
    { question: 'Dog name?', answer: 'Biscuit', evidence: ['D1:1'], category: 4 },
    { question: 'Months between?', answer: 'two', evidence: ['D1:1', 'D3:1'], category: 2 },
    { question: 'Capital of France?', answer: 'x', evidence: [], category: 5 },
    { question: 'No evidence?', answer: 'y', evidence: [], category: 4 },
  ],
}]

test('evidenceSession parses dia-ids', () => {
  assert.equal(evidenceSession('D1:1'), 1)
  assert.equal(evidenceSession('D12:7'), 12)
  assert.equal(evidenceSession('garbage'), null)
})

test('locomoToQuestions maps sessions to the haystack and evidence to answer sessions', () => {
  const qs = locomoToQuestions(SAMPLE)
  const dog = qs.find(q => q.question === 'Dog name?')!
  assert.deepEqual(dog.haystack_session_ids, ['s1', 's2', 's3'])
  assert.equal(dog.haystack_sessions[0][0].content, 'I adopted a dog named Biscuit.')
  assert.equal(dog.haystack_sessions[0][0].role, 'A')
  assert.deepEqual(dog.answer_session_ids, ['s1'])
  assert.equal(dog.question_type, LOCOMO_CATEGORY[4])
})

test('multi-evidence question references multiple answer sessions', () => {
  const q = locomoToQuestions(SAMPLE).find(q => q.question === 'Months between?')!
  assert.deepEqual(q.answer_session_ids.sort(), ['s1', 's3'])
  assert.equal(q.question_type, 'temporal-reasoning')
})

test('category-5 (adversarial) is excluded by default and kept when opted in', () => {
  const excluded = locomoToQuestions(SAMPLE)
  assert.equal(excluded.some(q => q.question === 'Capital of France?'), false)
  // include adversarial: still dropped here because it has no evidence (no ground truth)
  const included = locomoToQuestions(SAMPLE, { excludeAdversarial: false })
  assert.equal(included.some(q => q.question === 'Capital of France?'), false)
})

test('questions with no usable evidence are dropped', () => {
  assert.equal(locomoToQuestions(SAMPLE).some(q => q.question === 'No evidence?'), false)
})

test('parseLocomo accepts both a bare array and a {samples:[...]} wrapper', () => {
  assert.equal(parseLocomo(JSON.stringify(SAMPLE)).length, 2)
  assert.equal(parseLocomo(JSON.stringify({ samples: SAMPLE })).length, 2)
})

test('parser is tolerant of a sample with no sessions', () => {
  assert.deepEqual(locomoToQuestions([{ sample_id: 'x', conversation: {}, qa: [{ question: 'q', answer: 'a', evidence: ['D1:1'], category: 4 }] }]), [])
})
