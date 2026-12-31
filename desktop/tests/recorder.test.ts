// Recording a meeting (#160): what comes late must not touch another recording, and lost sound is counted.
import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { beforeEach, test } from 'node:test'

class ApiError extends Error {
  status: number
  constructor(status: number) {
    super(String(status))
    this.status = status
  }
}

type Push = (pcm: ArrayBuffer, level: number) => void
const calls: string[] = []
const fake = {
  ApiError,
  TARGET_RATE: 16000,
  push: {} as Record<string, Push>,
  on: new Set<string>(),
  begin: async (): Promise<{ id: string }> => ({ id: 'A' }),
  audio: async (_id: string): Promise<void> => {},
  sound: async (): Promise<object> => stream(),
  loopback: async (): Promise<void> => {}
}
const mic = (name: string) => {
  fake.on.add(name)
  return { stop: () => void fake.on.delete(name) }
}
const stream = () => {
  fake.on.add('sound')
  const track = { stop: () => void fake.on.delete('sound') }
  return { getVideoTracks: () => [], getAudioTracks: () => [track], getTracks: () => [track] }
}
Object.assign(globalThis, {
  window: globalThis,
  fakes: {
    ...fake,
    getBridge: () => ({ platform: 'win32' }),
    startMic: async (push: Push) => ((fake.push.you = push), mic('mic')),
    streamPcm: async (s: { getTracks: () => Array<{ stop: () => void }> }, push: Push) => {
      await fake.loopback()
      fake.push.others = push
      const m = mic('loopback')
      return { stop: () => (m.stop(), s.getTracks().forEach((t) => t.stop())) }
    },
    api: {
      meetings: {
        begin: () => (calls.push('begin'), fake.begin()),
        audio: (id: string, track: string, at: number) => (calls.push(`audio ${id} ${track} ${at > 1000 ? 'late' : 'ok'}`), fake.audio(id)),
        stop: async (id: string, missed: number) => void calls.push(`stop ${id} ${missed}`),
        remove: async (id: string) => void calls.push(`remove ${id}`)
      }
    }
  }
})
Object.defineProperty(navigator, 'mediaDevices', { value: { getDisplayMedia: () => fake.sound() }, configurable: true })
registerHooks({
  resolve: (name, context, next) => (name.startsWith('@/') ? { url: 'fakes:all', shortCircuit: true } : next(name, context)),
  load: (url, context, next) =>
    url === 'fakes:all'
      ? {
          format: 'module',
          shortCircuit: true,
          source: `export const { ApiError, TARGET_RATE, getBridge, startMic, streamPcm, api } = globalThis.fakes`
        }
      : next(url, context)
})
const { cancelStarting, meetingEnded, StartCanceled, startRecording, stopRecording, useRecorder } = await import('../src/features/meetings/recorder.ts')

const SECOND = 32000
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms))
const held = <T>(value: T) => {
  let go!: () => void
  return { promise: new Promise<T>((r) => (go = () => r(value))), go: () => go() }
}
const id = () => useRecorder.getState().id

beforeEach(() => {
  calls.length = 0
  fake.on.clear()
  fake.begin = async () => ({ id: 'A' })
  fake.audio = async () => {}
  fake.sound = async () => stream()
  fake.loopback = async () => {}
})

test('stopping sends the rest and turns everything off', async () => {
  assert.equal(await startRecording(''), 'A')
  fake.push.you!(new ArrayBuffer(SECOND), 0.1)
  await stopRecording()
  assert.deepEqual(calls, ['begin', 'audio A you ok', 'stop A 0'])
  assert.equal(fake.on.size, 0)
  assert.equal(id(), null)
})

test('the clock starts with the meeting, not while the system asks for the microphone', async () => {
  fake.sound = async () => (await wait(1500), stream())
  await startRecording('')
  assert.ok(Date.now() - useRecorder.getState().startedAt < 500)
  fake.push.you!(new ArrayBuffer(320), 0.1)
  await stopRecording()
  assert.ok(calls.includes('audio A you ok'))
})

test('cancel while it starts: nothing is recorded and nothing stays on', async () => {
  const sound = held(null)
  fake.sound = async () => (await sound.promise, stream())
  const starting = startRecording('')
  cancelStarting()
  assert.equal(useRecorder.getState().starting, false)
  sound.go()
  await assert.rejects(starting, StartCanceled)
  assert.deepEqual(calls, [])
  assert.equal(fake.on.size, 0)
})

test('ended by the engine while the computer sound is set up: that sound is turned off too', async () => {
  const loopback = held(null)
  fake.loopback = async () => void (await loopback.promise)
  const starting = startRecording('')
  await wait(10)
  meetingEnded({ id: 'A', recording: null })
  loopback.go()
  await assert.rejects(starting, StartCanceled)
  assert.equal(fake.on.size, 0)
  assert.equal(id(), null)
})

test('late news about the last meeting does not end the new one', async () => {
  const upload = held(null)
  fake.audio = async (m) => {
    if (m !== 'A') return
    await upload.promise
    throw new ApiError(409)
  }
  await startRecording('')
  fake.push.you!(new ArrayBuffer(SECOND * 5), 0.1) // an upload that is still on its way
  meetingEnded({ id: 'A', recording: null })
  fake.begin = async () => ({ id: 'B' })
  await startRecording('')
  upload.go()
  meetingEnded({ id: 'A', recording: null })
  await wait(10)
  assert.equal(id(), 'B')
  assert.ok(fake.on.has('mic') && fake.on.has('loopback'))
  meetingEnded({ id: 'B', recording: null })
  assert.equal(id(), null)
  assert.equal(fake.on.size, 0)
})

test('stop tries again when the engine hiccups, and says how much sound was lost', async () => {
  let failures = 1
  fake.audio = async () => {
    if (failures-- > 0) throw new ApiError(500)
  }
  await startRecording('')
  fake.push.you!(new ArrayBuffer(SECOND), 0.1)
  await stopRecording()
  assert.deepEqual(calls, ['begin', 'audio A you ok', 'audio A you ok', 'stop A 0'])

  calls.length = 0
  failures = Infinity
  await startRecording('')
  fake.push.you!(new ArrayBuffer(SECOND * 2), 0.1)
  await stopRecording()
  assert.equal(calls.at(-1), 'stop A 2000')
  assert.equal(calls.filter((c) => c.startsWith('audio')).length, 6)
})
