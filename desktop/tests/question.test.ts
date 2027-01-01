import assert from 'node:assert/strict'
import { test } from 'node:test'
import { missing, startValues, toAnswer } from '../src/features/chat/question.ts'
import type { QuestionField } from '../src/lib/types.ts'

const f = (name: string, kind: QuestionField['kind'], more: Partial<QuestionField> = {}): QuestionField => ({ name, label: name, help: '', kind, required: false, ...more })
const fields = [
  f('seat', 'choice', { required: true, options: [{ value: 'in', label: 'Inside' }, { value: 'out', label: 'Terrace' }] }),
  f('people', 'integer', { default: 2 }),
  f('quiet', 'boolean'),
  f('extras', 'choices', { options: [{ value: 'cake', label: 'Cake' }] }),
  f('note', 'text')
]

test('a form starts with the app’s own defaults and waits for what it needs', () => {
  const start = startValues(fields)
  assert.deepEqual(start, { seat: '', people: '2', quiet: false, extras: [], note: '' })
  assert.equal(missing(fields, start), true)
  assert.equal(missing(fields, { ...start, seat: 'out' }), false)
})

test('numbers go out as numbers and empty fields stay out', () => {
  assert.deepEqual(toAnswer(fields, { ...startValues(fields), seat: 'out', people: '3' }), { seat: 'out', people: 3, quiet: false, extras: [] })
  assert.equal(toAnswer(fields, { people: 'two' }).people, 'two')
})
