// A reply that fails always leaves its error in the chat (#582): live, whatever streamed before it, and after a reload.
// Run with `npm test` (no Electron needed).
import assert from 'node:assert/strict'
import { after, beforeEach, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'
import type { TimelineItem } from '../src/lib/chatFold.ts'
import type { TranscriptMessage } from '../src/lib/types.ts'

// Load the real chat store with the renderer's path alias, without starting Electron.
const vite = await createServer({
  root: fileURLToPath(new URL('../', import.meta.url)),
  configFile: false,
  resolve: { alias: { '@': fileURLToPath(new URL('../src', import.meta.url)) } },
  esbuild: { jsx: 'automatic' },
  optimizeDeps: { noDiscovery: true },
  server: { middlewareMode: true, ws: false, watch: null },
  appType: 'custom',
  logLevel: 'error'
})
after(() => vite.close())

const { useChat, liveItems } = await vite.ssrLoadModule('/src/stores/chat.ts')
const { foldTranscript, emptyTurn } = await vite.ssrLoadModule('/src/lib/chatFold.ts')
const { api } = await vite.ssrLoadModule('/src/lib/api.ts')

const FAILURE = "Claude Code isn't signed in. Open a terminal, run claude and sign in, then try again."
const at = '2026-12-27T00:00:00Z'
const userRow: TranscriptMessage = { id: 'u', role: 'user', content: 'hi', created_at: at }
const failedRow: TranscriptMessage = {
  id: 'e',
  role: 'event',
  name: 'turn_failed',
  content: JSON.stringify({ event: 'turn_failed', message: FAILURE, code: null }),
  created_at: at
}
const toolRows: TranscriptMessage[] = [
  { id: 'a', role: 'assistant', content: null, created_at: at, tool_calls: [{ id: 'c', type: 'function', function: { name: 'clock', arguments: '{}' } }] },
  { id: 't', role: 'tool', content: '{"time": "9:00"}', tool_call_id: 'c', name: 'clock', created_at: at }
]
const ids = { session_id: 'chat', turn_id: 'turn' }
const errors = (items: TimelineItem[]) => items.map((i) => (i.kind === 'assistant' ? i.error?.message : undefined)).filter(Boolean)

/** Play a new chat's events into the store, with `rows` as what the engine saved, and return what the chat shows. */
async function play(events: object[], rows: TranscriptMessage[]): Promise<TimelineItem[]> {
  api.sessions.messages = async () => rows
  useChat.setState({
    live: {
      'pending:c1': {
        key: 'pending:c1', sessionId: null, clientId: 'c1', turn: emptyTurn('a-c1'), streaming: true, baseCount: 0,
        user: { kind: 'user', id: 'u-c1', text: 'hi', attachments: [], createdAt: at, pending: true },
        request: { text: 'hi' }, transport: 'ws', steers: []
      }
    }
  })
  for (const ev of [{ type: 'session', session_id: 'chat', client_id: 'c1' }, ...events]) useChat.getState().handleEvent(ev)
  await new Promise((r) => setTimeout(r, 20)) // the saved messages are read again after `done`
  const live = useChat.getState().live.chat
  return live ? liveItems(live) : foldTranscript(rows)
}

const fail = [
  { ...ids, type: 'error', message: FAILURE, recoverable: false, code: null },
  { ...ids, type: 'done', content: '', message_id: null, error: FAILURE }
]

beforeEach(() => useChat.setState({ live: {}, resolved: {} }))

test('a failed reply keeps its error, whatever came before it', async () => {
  const text = { ...ids, type: 'text_delta', text: 'Let me ' }
  const tool = [
    { ...ids, type: 'tool_call', call_id: 'c', name: 'clock', arguments: {} },
    { ...ids, type: 'tool_result', call_id: 'c', name: 'clock', result: { time: '9:00' }, is_error: false, duration_ms: 1 }
  ]
  assert.deepEqual(errors(await play(fail, [userRow])), [FAILURE])
  assert.deepEqual(errors(await play([text, ...fail], [userRow])), [FAILURE])
  assert.deepEqual(errors(await play([...tool, ...fail], [userRow, ...toolRows])), [FAILURE])
})

test('a finished reply still switches to the saved messages', async () => {
  const saved: TranscriptMessage = { id: 'm', role: 'assistant', content: 'Hello.', created_at: at }
  await play([{ ...ids, type: 'text_delta', text: 'Hello.' }, { ...ids, type: 'done', content: 'Hello.', message_id: 'm' }], [userRow, saved])
  assert.equal(useChat.getState().live.chat, undefined)
})

test('a reopened chat shows the saved error on the reply that failed', () => {
  assert.deepEqual(errors(foldTranscript([userRow, failedRow])), [FAILURE])
  const items = foldTranscript([userRow, ...toolRows, failedRow, { ...userRow, id: 'u2', content: 'again' }])
  assert.deepEqual(items.map((i: TimelineItem) => i.kind), ['user', 'assistant', 'user'])
  assert.deepEqual(errors(items), [FAILURE])
})
