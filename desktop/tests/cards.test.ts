// Cards in the chat (#190): what a page of another program gets from the window, and the page a card runs as.
// Run with `npm test` (no Electron needed).
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { answerApp, toolResult, type AppHost } from '../src/features/chat/cards/appHost.ts'
import { cardLook, cardPage } from '../src/features/chat/cards/cardPage.ts'

type Message = { id?: number; method?: string; result?: Record<string, unknown>; error?: { code: number; message: string }; params?: Record<string, unknown> }

function host(over: Partial<AppHost> = {}): { host: AppHost; sent: Message[]; asked: unknown[] } {
  const sent: Message[] = []
  const asked: unknown[] = []
  return {
    sent,
    asked,
    host: {
      version: '3', dark: true, toolName: 'mcp_trains_next', arguments: { station: 'Pune' },
      result: () => toolResult({ content: '{"platform": 4}' }),
      send: (m) => void sent.push(m as Message),
      resize: (h) => void asked.push(['height', h]),
      callTool: async (name, args) => (asked.push([name, args]), { content: [] }),
      openLink: async (url) => (asked.push(url), url.includes('good')),
      ...over
    }
  }
}
const call = (method: string, params: object = {}, id: number | undefined = 1) => ({ jsonrpc: '2.0', ...(id === undefined ? {} : { id }), method, params })
const tell = (method: string, params: object = {}) => ({ jsonrpc: '2.0', method, params })

test('an app is greeted, then gets its own input and result', async () => {
  const h = host()
  assert.equal(await answerApp(call('ui/initialize'), h.host), false)
  assert.equal(h.sent[0].result?.protocolVersion, '2026-01-26')
  assert.equal((h.sent[0].result?.hostContext as { theme: string }).theme, 'dark')
  assert.equal(await answerApp(tell('ui/notifications/initialized'), h.host), true)
  assert.deepEqual(h.sent.slice(1).map((m) => m.method), ['ui/notifications/tool-input', 'ui/notifications/tool-result'])
  assert.deepEqual(h.sent[1].params, { arguments: { station: 'Pune' } })
  assert.deepEqual(h.sent[2].params?.structuredContent, { platform: 4 })
})

test('no result is sent while the tool runs', async () => {
  const h = host({ result: () => undefined })
  await answerApp(tell('ui/notifications/initialized'), h.host)
  assert.deepEqual(h.sent.map((m) => m.method), ['ui/notifications/tool-input'])
})

test('links open only when the user agrees, and only web links', async () => {
  const h = host()
  await answerApp(call('ui/open-link', { url: 'https://good.example' }), h.host)
  await answerApp(call('ui/open-link', { url: 'https://other.example' }), h.host)
  await answerApp(call('ui/open-link', { url: 'file:///C:/x.exe' }), h.host)
  assert.deepEqual(h.asked, ['https://good.example', 'https://other.example'])
  assert.deepEqual(h.sent.map((m) => !!m.error), [false, true, true])
})

test('a refused tool and everything unknown answer with an error', async () => {
  const h = host({ callTool: async () => { throw new Error('An app in the chat can only look things up.') } })
  await answerApp(call('tools/call', { name: 'book' }), h.host)
  await answerApp(call('ui/message', { content: [] }), h.host)
  await answerApp(call('sampling/createMessage'), h.host)
  assert.match(h.sent[0].error!.message, /look things up/)
  assert.deepEqual(h.sent.slice(1).map((m) => m.error?.code), [-32601, -32601])
  for (const odd of [null, 'x', 3, [], { method: 'ui/initialize', id: 1 }, { jsonrpc: '2.0' }]) await answerApp(odd, h.host)
  assert.equal(h.sent.length, 3)
})

test('the height must be a number', async () => {
  const h = host()
  for (const height of [320, '9', NaN, Infinity]) await answerApp(tell('ui/notifications/size-changed', { height }), h.host)
  assert.deepEqual(h.asked, [['height', 320]])
})

test('stored results become tool results', () => {
  assert.deepEqual(toolResult({ error: 'No trains' }), { content: [{ type: 'text', text: 'No trains' }], isError: true })
  assert.deepEqual(toolResult({ content: 'Hi', structured: { a: 1 } }), { content: [{ type: 'text', text: 'Hi' }], structuredContent: { a: 1 } })
  assert.deepEqual(toolResult({ content: '[1, 2]' }), { content: [{ type: 'text', text: '[1, 2]' }] })
})

test('a card keeps its own line numbers and starts with the watcher', () => {
  const look = cardLook({ dark: true, fg: '#fff', muted: '#aaa', accent: '#f90', border: '#333', surface: '#111' })
  const page = cardPage('<p>one</p>\n<script>x</script>', look)
  assert.equal(page.split('\n').length, 2) // everything before the html is on its first line
  assert.ok(page.includes('sentientCard') && page.indexOf('sentientCard') < page.indexOf('<p>one</p>'))
  assert.match(look, /color-scheme:dark/)
})

test('full height becomes as high as needed, in styles only', () => {
  const body = (html: string) => cardPage(html, '').split('</script>').slice(1).join('</script>')
  assert.equal(body('<div class="a" style="min-height: 100vh; color: red">'), '<div class="a" style="min-height:auto; color: red">')
  assert.equal(body("<b style='height:100dvh'>"), "<b style='height:auto'>")
  assert.equal(body('<style>.a{height:100vh}.b{height:calc(100vh - 20px)}</style>'), '<style>.a{height:auto}.b{height:calc(320px - 20px)}</style>')
  const quiz = '<p>What is 100vh?</p><button data-answer="100vh">height: 100vh;</button><code>&lt;p style="height:100vh"&gt;</code>'
  assert.equal(body(quiz), quiz)
  for (const script of ['const a = "100vh"', `const b = '<div style="height:100vh"></div>'`, `const c = '<style>p{height:100vh}<\\/style>'`])
    assert.equal(body(`<script>${script}</script><p style="height:100vh">`), `<script>${script}</script><p style="height:auto">`)
})
