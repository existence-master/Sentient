import assert from 'node:assert/strict'
import { test } from 'node:test'
import { keepsFollowing } from '../src/lib/follow.ts'

const at = (scrollTop: number, scrollHeight = 2000) => ({ scrollTop, scrollHeight, clientHeight: 600 })

test('a smooth scroll on its way down keeps following, also when more arrives meanwhile', () => {
  assert.equal(keepsFollowing(at(1100), 1000, true), true)
  assert.equal(keepsFollowing(at(1200, 2600), 1100, true), true)
})

test('scrolling up stops it, and coming back to the end starts it again', () => {
  assert.equal(keepsFollowing(at(1100), 1400, true), false)
  assert.equal(keepsFollowing(at(1200), 1100, false), false)
  assert.equal(keepsFollowing(at(1390), 1200, false), true)
})

test('a nudge near the end is not leaving', () => {
  assert.equal(keepsFollowing(at(1350), 1400, true), true)
})
