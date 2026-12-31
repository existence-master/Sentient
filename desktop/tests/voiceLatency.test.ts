import assert from 'node:assert/strict'
import { test } from 'node:test'
import { answerTime } from '../src/features/voice/latency.ts'

test('the time counts from the last word the user said', () => {
  const t = answerTime({ wait_ms: 700, stt_ms: 400, first_tts_ms: 300, first_audio_ms: 1500, total_ms: 4000 })
  assert.equal(t?.label, 'answered in 2.2 s')
  assert.equal(t?.detail, 'Waiting for you to finish 0.7 s, understanding you 0.4 s, thinking 0.8 s, getting the voice ready 0.3 s')
})

test('a typed question has nothing to wait for or understand', () => {
  assert.equal(answerTime({ first_tts_ms: 200, first_audio_ms: 1200, total_ms: 2000 })?.detail, 'Thinking 1.0 s, getting the voice ready 0.2 s')
})

test('no time without sound', () => {
  assert.equal(answerTime(undefined), null)
  assert.equal(answerTime({ total_ms: 900 }), null)
})
