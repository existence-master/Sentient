import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { test } from 'node:test'

// only the pure helpers are tested here, so everything the hook needs is empty
registerHooks({
  resolve: (specifier, context, next) =>
    /^(@\/|react|sonner)/.test(specifier) ? { url: `data:text/javascript,${encodeURIComponent('export const useCallback=0,useNavigate=0,toast=0,qk=0,api=0,errorMessage=0,queryClient=0,useChat=0')}`, shortCircuit: true } : next(specifier, context)
})
const { injected, stayedDone } = await import('../src/features/chat/useBranch.ts')

test('the message comes back without losing what was already typed', () => {
  assert.equal(injected('', { text: 'Book the train', nonce: 1, keep: true }), 'Book the train')
  assert.equal(injected('and a hotel', { text: 'Book the train', nonce: 1, keep: true }), 'Book the train\n\nand a hotel')
  assert.equal(injected('typed', { text: 'A suggestion', nonce: 1 }), 'A suggestion')
})

test('undo empties the message box only when it was not edited', () => {
  assert.equal(injected('Book the train', { text: '', nonce: 1, replaces: 'Book the train' }), '')
  assert.equal(injected('Book the bus', { text: '', nonce: 1, replaces: 'Book the train' }), 'Book the bus')
})

test('it says what stays done', () => {
  assert.equal(stayedDone(0), undefined)
  assert.match(stayedDone(1) ?? '', /one thing/)
  assert.match(stayedDone(3) ?? '', /3 things/)
})
