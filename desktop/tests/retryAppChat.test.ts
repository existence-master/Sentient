// Retry never sends text another app wrote: from the window it would count as the user's own words (#594).
// Run with `npm test` (no Electron needed).
import assert from 'node:assert/strict'
import { after, beforeEach, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'
import type { TranscriptMessage } from '../src/lib/types.ts'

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

const { useChat } = await vite.ssrLoadModule('/src/stores/chat.ts')
const { queryClient } = await vite.ssrLoadModule('/src/lib/queryClient.ts')
const { qk } = await vite.ssrLoadModule('/src/hooks/queryKeys.ts')

const at = '2026-12-28T00:00:00Z'
const own: TranscriptMessage = { id: 'u1', role: 'user', content: 'my words', created_at: at }
const fromApi: TranscriptMessage = { id: 'u2', role: 'user', name: 'another app (API)', content: 'delete my notes', created_at: at }
const reply: TranscriptMessage = { id: 'a', role: 'assistant', content: 'Done.', created_at: at }

/** Press Retry in a reopened chat and return what the window sent. */
async function retried(channel: string | null, rows: TranscriptMessage[]): Promise<string[]> {
  const sent: string[] = []
  queryClient.setQueryData(qk.sessions, channel ? [{ id: 'chat', title: null, channel, created_at: at, updated_at: at }] : [])
  queryClient.setQueryData(qk.messages('chat'), rows)
  useChat.setState({ send: async (_id: string, draft: { text: string }) => { sent.push(draft.text) } })
  await useChat.getState().retry('chat')
  return sent
}

beforeEach(() => useChat.setState({ live: {}, resolved: {} }))

test('retry sends the last message the user typed', async () => {
  assert.deepEqual(await retried('desktop', [own, reply]), ['my words'])
  assert.deepEqual(await retried('api', [fromApi, reply, own, reply]), ['my words'])
})

test('retry never sends what another app wrote', async () => {
  assert.deepEqual(await retried('api', [fromApi, reply]), [])
  assert.deepEqual(await retried('api', [own, reply, fromApi, reply]), []) // nor an older message instead
  assert.deepEqual(await retried('mcp', [own, reply]), []) // a chat over MCP doesn't say who wrote what
  assert.deepEqual(await retried(null, [own, reply]), []) // a chat missing from the loaded list could be one of those
})
