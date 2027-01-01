/** A goal split between helpers (#109): what the card and the tray say. Run with `npm test`. */
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { coordinatorProgress, helpersWorking, partStatus } from '../src/features/chat/helpers.ts'

const helper = (subagent_id: string, parent_call_id: string | null, status: 'running' | 'completed' | 'error' = 'running') => ({ subagent_id, parent_call_id, status })

test('how far it is', () => {
  const all = [helper('a', 'boss', 'completed'), helper('b', 'boss', 'error'), helper('c', 'boss')]
  assert.equal(coordinatorProgress(3, all), '2 of 3 parts done')
  assert.equal(coordinatorProgress(3, [...all.slice(0, 2), helper('c', 'boss', 'completed')]), 'Putting the results together')
  assert.equal(coordinatorProgress(3, []), '0 of 3 parts done')
})

test('a coordinator counts as its helpers', () => {
  const boss = helper('boss', 'call')
  const other = helper('x', 'call2')
  assert.equal(helpersWorking([boss, other], [boss, other, helper('a', 'boss'), helper('b', 'boss'), helper('c', 'boss', 'completed')]), 3)
  assert.equal(helpersWorking([boss], [boss]), 1)
})

test('a part whose helper is not in the list is never called done', () => {
  assert.equal(partStatus(helper('a', 'boss', 'error'), false), 'error')
  assert.equal(partStatus(undefined, true), 'awaiting_result')
  assert.equal(partStatus(undefined, false), 'unknown')
})
