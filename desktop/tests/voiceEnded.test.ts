// Voice session ended lifecycle: levelTimer cleanup when playback finishes before/after `ended` and on restart (#678).
import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { beforeEach, test } from 'node:test'

let nextIntervalId = 1
const activeIntervals = new Map<number, () => void>()

interface FakeSource {
  buffer: { duration: number } | null
  onended: (() => void) | null
  connect: () => void
  start: () => void
  stop: () => void
}

const sources: FakeSource[] = []
let decodeBehavior: () => Promise<{ duration: number }> = async () => ({ duration: 0.5 })

class FakeAudioContext {
  state = 'running'
  currentTime = 0
  createGain() {
    return {
      gain: { setTargetAtTime: () => {} },
      connect: () => {}
    }
  }
  createAnalyser() {
    return {
      fftSize: 512,
      connect: () => {},
      getFloatTimeDomainData: (arr: Float32Array) => arr.fill(0)
    }
  }
  destination = {}
  resume() {
    return Promise.resolve()
  }
  decodeAudioData() {
    return decodeBehavior()
  }
  createBufferSource(): FakeSource {
    const src: FakeSource = {
      buffer: null,
      onended: null,
      connect: () => {},
      start: () => {},
      stop: () => {}
    }
    sources.push(src)
    return src
  }
}

class FakeWebSocket {
  static OPEN = 1
  static CLOSED = 3
  static instances: FakeWebSocket[] = []
  readyState = FakeWebSocket.OPEN
  binaryType = ''
  onopen: (() => void) | null = null
  onmessage: ((ev: { data: string | ArrayBuffer }) => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  sent: string[] = []
  constructor(_url: string) {
    FakeWebSocket.instances.push(this)
  }
  send(data: string) {
    this.sent.push(data)
  }
  close() {
    this.readyState = FakeWebSocket.CLOSED
  }
  emit(msg: object | ArrayBuffer) {
    this.onmessage?.({ data: msg instanceof ArrayBuffer ? msg : JSON.stringify(msg) })
  }
}

class MicError extends Error {}

Object.assign(globalThis, {
  window: {
    setInterval: (fn: () => void) => {
      const id = nextIntervalId++
      activeIntervals.set(id, fn)
      return id
    },
    clearInterval: (id?: number) => {
      if (id !== undefined) activeIntervals.delete(id)
    },
    setTimeout: () => 0
  },
  AudioContext: FakeAudioContext,
  WebSocket: FakeWebSocket,
  fakes: {
    toast: Object.assign(() => {}, { error: () => {} }),
    api: { voice: { socketUrl: () => 'ws://localhost/ws/voice' } },
    qk: { voiceStatus: ['voiceStatus'] },
    queryClient: { getQueryData: () => undefined },
    uid: () => 'id-1',
    MicError,
    TARGET_RATE: 16000,
    startMic: async () => ({ stop: () => {}, setEnabled: () => {} })
  }
})

registerHooks({
  resolve: (name, context, next) => {
    if (name === 'sonner' || name.startsWith('@/') || name === './audio/capture' || name === './audio/capture.ts') {
      return { url: 'fakes:voice', shortCircuit: true }
    }
    if (name === './audio/player') {
      return next('./audio/player.ts', context)
    }
    return next(name, context)
  },
  load: (url, context, next) =>
    url === 'fakes:voice'
      ? {
          format: 'module',
          shortCircuit: true,
          source: `export const { toast, api, qk, queryClient, uid, MicError, TARGET_RATE, startMic } = globalThis.fakes`
        }
      : next(url, context)
})

const { voice, useVoiceStore } = await import('../src/features/voice/session.ts')

const flushMicrotasks = async () => {
  await Promise.resolve()
  await Promise.resolve()
}

beforeEach(() => {
  voice.reset()
  activeIntervals.clear()
  sources.length = 0
  FakeWebSocket.instances.length = 0
  decodeBehavior = async () => ({ duration: 0.5 })
})

test('clears levelTimer immediately when goodbye playback finishes before ended arrives', async () => {
  await voice.start()
  const ws = FakeWebSocket.instances.at(-1)!
  ws.emit({ type: 'ready', session_id: 's1', stt: 'fake', tts: 'fake', sample_rate: 16000 })
  ws.emit({ type: 'audio', format: 'wav', sentence_index: 0, text: 'Goodbye.', session_id: 's1' })
  ws.emit(new ArrayBuffer(8))
  await flushMicrotasks()

  assert.equal(sources.length, 1)
  // Goodbye finishes playing before `ended` arrives.
  sources[0].onended?.()
  ws.emit({ type: 'ended', reason: 'end_phrase', phrase: 'goodbye', mode: 'conversation', session_id: 's1' })

  assert.equal(useVoiceStore.getState().phase, 'ended')
  assert.equal(activeIntervals.size, 0)
})

test('retains levelTimer while goodbye is playing and clears it when playback finishes after ended', async () => {
  await voice.start()
  const ws = FakeWebSocket.instances.at(-1)!
  ws.emit({ type: 'ready', session_id: 's1', stt: 'fake', tts: 'fake', sample_rate: 16000 })
  ws.emit({ type: 'audio', format: 'wav', sentence_index: 0, text: 'Goodbye.', session_id: 's1' })
  ws.emit(new ArrayBuffer(8))
  await flushMicrotasks()

  ws.emit({ type: 'ended', reason: 'end_phrase', phrase: 'goodbye', mode: 'conversation', session_id: 's1' })
  assert.equal(useVoiceStore.getState().phase, 'ended')
  assert.equal(activeIntervals.size, 1)

  sources[0].onended?.()
  assert.equal(activeIntervals.size, 0)
})

test('retains levelTimer while goodbye is still decoding and clears it if decode fails after ended', async () => {
  let rejectDecode!: (err: Error) => void
  decodeBehavior = () => new Promise((_, reject) => { rejectDecode = reject })

  await voice.start()
  const ws = FakeWebSocket.instances.at(-1)!
  ws.emit({ type: 'ready', session_id: 's1', stt: 'fake', tts: 'fake', sample_rate: 16000 })
  ws.emit({ type: 'audio', format: 'wav', sentence_index: 0, text: 'Goodbye.', session_id: 's1' })
  ws.emit(new ArrayBuffer(8))

  ws.emit({ type: 'ended', reason: 'end_phrase', phrase: 'goodbye', mode: 'conversation', session_id: 's1' })
  assert.equal(activeIntervals.size, 1)

  rejectDecode(new Error('bad wav'))
  await flushMicrotasks()
  assert.equal(activeIntervals.size, 0)
})

test('clears previous levelTimer when restarting before goodbye finishes', async () => {
  await voice.start()
  const ws1 = FakeWebSocket.instances.at(-1)!
  ws1.emit({ type: 'ready', session_id: 's1', stt: 'fake', tts: 'fake', sample_rate: 16000 })
  ws1.emit({ type: 'audio', format: 'wav', sentence_index: 0, text: 'Goodbye.', session_id: 's1' })
  ws1.emit(new ArrayBuffer(8))
  await flushMicrotasks()

  ws1.emit({ type: 'ended', reason: 'end_phrase', phrase: 'goodbye', mode: 'conversation', session_id: 's1' })
  assert.equal(activeIntervals.size, 1)

  // User clicks "Talk again" while goodbye audio is still playing.
  await voice.start()
  assert.equal(activeIntervals.size, 1)

  voice.stop()
  assert.equal(activeIntervals.size, 0)
})
