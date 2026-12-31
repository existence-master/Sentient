import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { test } from 'node:test'

// only the pure helpers are tested here, so everything the hook needs is empty
registerHooks({
  resolve: (specifier, context, next) =>
    /^(@\/|@tanstack|react|sonner|zustand)/.test(specifier) ? { url: `data:text/javascript,${encodeURIComponent('export const useCallback=0,useRef=0,useState=0,useNavigate=0,toast=0,qk=0,api=0,errorMessage=0,isApiError=0,queryClient=0,useChat=0,isCancelledError=0,create=()=>()=>0')}`, shortCircuit: true }
    : specifier.startsWith('./') && !specifier.endsWith('.ts') ? next(`${specifier}.ts`, context) : next(specifier, context)
})
const { savedId, stayedDone, withDraft } = await import('../src/features/chat/useBranch.ts')
const { draftOf, keepDraft, putDraft, registerBox } = await import('../src/features/chat/drafts.ts')

test('the message comes back without losing what was already typed', () => {
  assert.equal(withDraft('Book the train', ''), 'Book the train')
  assert.equal(withDraft('Book the train', 'and a hotel'), 'Book the train\n\nand a hotel')
})

test('a draft changes in the open box, and also when its chat is not open', () => {
  let shown = 'typed'
  const close = registerBox('a', (t) => (shown = t))
  putDraft('a', 'Book the train')
  putDraft('b', 'Other chat')
  assert.deepEqual([shown, draftOf('a'), draftOf('b')], ['Book the train', 'Book the train', 'Other chat'])
  close()
  putDraft('a', '')
  assert.deepEqual([shown, draftOf('a')], ['Book the train', ''])
  keepDraft('b', '')
  assert.equal(draftOf('b'), '')
})

test('it says what stays done', () => {
  assert.equal(stayedDone(0), undefined)
  assert.match(stayedDone(1) ?? '', /one thing/)
  assert.match(stayedDone(3) ?? '', /3 things/)
})

test('a reply still shown as it came in has its saved id, and so does the message it answers', () => {
  const rows = [
    { id: 'm1', role: 'user' }, { id: 'm2', role: 'assistant' },
    { id: 'm3', role: 'user' }, { id: 'm4', role: 'tool' }, { id: 'm5', role: 'user', interjection: true }, { id: 'm6', role: 'assistant' }
  ] as never
  const live = { user: { id: 'u-1' }, turn: { id: 'a-1', messageId: 'm6' } } as never
  assert.equal(savedId('m1', rows, undefined), 'm1')
  assert.equal(savedId('u-1', rows, live), 'm3')
  assert.equal(savedId('a-1', rows, live), 'm6')
  assert.equal(savedId('u-0', rows, live), undefined)
  assert.equal(savedId('a-1', rows, { user: { id: 'u-1' }, turn: { id: 'a-1', messageId: null } } as never), undefined) // stopped: not saved
})
