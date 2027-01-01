import assert from 'node:assert/strict'
import { test } from 'node:test'
import { filterText } from '../src/features/tasks/filterText.ts'

const say = (f: Record<string, unknown>) => filterText(f, (field, v) => `${field}=${JSON.stringify(v)}`)

test('groups in a filter keep their meaning', () => {
  assert.equal(say({ $or: [{ subject: 'A' }, { subject: 'B' }], to: 'm' }), '(subject="A" or subject="B") and to="m"')
  assert.equal(say({ $or: [{ from: 'a', to: 'b' }, { from: 'c' }] }), '(from="a" and to="b") or from="c"')
  assert.equal(say({ $not: { $or: [{ a: 1 }, { b: 2 }] }, c: 3 }), 'not (a=1 or b=2) and c=3')
  assert.equal(say({ $and: [{ $or: [{ a: 1 }, { b: 2 }] }, { $or: [{ c: 3 }] }] }), '(a=1 or b=2) and c=3')
})

test('a condition that never matches says so', () => {
  assert.equal(say({ $or: [] }), 'nothing')
  assert.equal(say({ $and: [null] }), 'nothing')
  assert.equal(say({ $and: [] }), 'anything')
  assert.equal(say({ $or: 'x', a: 1 }), 'nothing and a=1')
  assert.equal(say({ $not: 5 }), 'not (nothing)')
  assert.equal(say({ $or: [{}, { a: 1 }] }), 'anything or a=1')
  assert.equal(say({ $or: [{ subject: {} }, { subject: 'A' }] }), 'anything or subject="A"')
})
