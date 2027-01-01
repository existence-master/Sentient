import assert from 'node:assert/strict'
import { test } from 'node:test'
import { isOver, toLocalInput } from '../src/features/memory/actUntil.ts'

const now = new Date('2027-01-08T18:00:00Z').getTime()

test('a memory is over once its time has come, and never without one', () => {
  assert.equal(isOver({ act_until: '2027-01-08T18:00:00+00:00' }, now), true)
  assert.equal(isOver({ act_until: '2027-01-08T18:00:01+00:00' }, now), false)
  assert.equal(isOver({ act_until: null }, now), false)
  assert.equal(isOver({}, now), false)
})

test('the time goes into the field in local time and comes back the same', () => {
  const field = toLocalInput('2027-01-08T12:30:00+00:00')
  assert.match(field, /^2027-01-0\dT\d\d:\d\d$/)
  assert.equal(new Date(field).toISOString(), '2027-01-08T12:30:00.000Z')
  assert.equal(toLocalInput(null), '')
})
