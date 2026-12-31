import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { test } from 'node:test'

// the real stores and query client, with only the engine replaced
const src = new URL('../src/', import.meta.url)
registerHooks({
  resolve: (specifier, context, next) => {
    if (specifier === '@/lib/api' || specifier === './api') return { url: `data:text/javascript,${encodeURIComponent('export const api = globalThis.engine; export const isApiError = () => true; export const errorMessage = String')}`, shortCircuit: true }
    if (specifier.startsWith('@/')) return next(new URL(`${specifier.slice(2)}.ts`, src).href, context)
    return next(specifier, context)
  }
})
let answer: () => Promise<unknown[]> = async () => []
Object.assign(globalThis, { engine: { sessions: { messages: () => answer() } } })
const { caughtUp, isBehind, readAgain, useMoved } = await import('../src/features/chat/reread.ts')
const { attachedTo, dropAttached, setAttached } = await import('../src/features/chat/attachmentStore.ts')
const { queryClient } = await import('../src/lib/queryClient.ts')
const { qk } = await import('../src/hooks/queryKeys.ts')

const later = () => new Promise((r) => setTimeout(r, 5))
const readAt = (id: string) => queryClient.getQueryState(qk.messages(id))?.dataUpdatedAt
const behind = (id: string) => isBehind(useMoved.getState().since[id], readAt(id))
const refuse = async () => {
  throw new Error('no')
}

test('a chat whose messages moved is behind until a read works', async () => {
  answer = async () => [1, 2]
  await queryClient.fetchQuery({ queryKey: qk.messages('a'), queryFn: answer })
  assert.equal(behind('a'), false)
  answer = async () => (await later(), refuse())
  await assert.rejects(readAgain('a'))
  assert.equal(behind('a'), true)
  assert.equal(await caughtUp('a'), false) // nothing is sent
  answer = async () => (await later(), [1])
  assert.equal(await caughtUp('a'), true)
  assert.equal(behind('a'), false)
  assert.deepEqual(queryClient.getQueryData(qk.messages('a')), [1])
})

test('a read that began before the messages moved does not count, and two at once agree', async () => {
  let old: (rows: unknown[]) => void = () => undefined
  answer = () => new Promise((r) => (old = r))
  const before = queryClient.fetchQuery({ queryKey: qk.messages('b'), queryFn: () => answer() }).catch(() => undefined)
  await later()
  answer = async () => (await later(), ['new'])
  const both = [readAgain('b'), readAgain('b')]
  old(['old'])
  await Promise.all([before, ...both])
  assert.deepEqual(queryClient.getQueryData(qk.messages('b')), ['new'])
  assert.equal(behind('b'), false)
})

test('files stay with their chat, and an upload goes on while it is closed', () => {
  const file = { id: '1', file: null as never, status: 'uploading' as const, progress: 0, size: 1, mime: '' }
  setAttached('a', () => [file])
  setAttached('b', () => [{ ...file, id: '2' }])
  setAttached('a', (l) => l.map((x) => ({ ...x, status: 'done' as const, name: 'uploads/a.pdf' })))
  assert.deepEqual([attachedTo('a')[0].name, attachedTo('b')[0].status, attachedTo('c').length], ['uploads/a.pdf', 'uploading', 0])
  let stopped = false
  setAttached('b', (l) => l.map((x) => ({ ...x, abort: { abort: () => (stopped = true) } as never })))
  dropAttached('b')
  assert.deepEqual([attachedTo('b').length, stopped, attachedTo('a').length], [0, true, 1])
})
