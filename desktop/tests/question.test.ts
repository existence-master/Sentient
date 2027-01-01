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

test('a default moment is shown in this computer’s time, and goes back as the same moment', () => {
  const when = [f('when', 'text', { required: true, format: 'date-time', default: '2027-01-01T12:30:00Z' })]
  const start = startValues(when)
  assert.match(String(start.when), /^\d{4}-\d\d-\d\dT\d\d:\d\d$/)
  assert.equal(toAnswer(when, start).when, '2027-01-01T12:30:00.000Z')
  for (const exact of ['2027-01-01T12:30:45.000Z', '2027-01-01T12:30:45.120Z', '2027-01-01T12:30:00.007Z']) {
    assert.equal(toAnswer(when, startValues([{ ...when[0], default: exact }])).when, exact)
  }
  const broken = startValues([{ ...when[0], default: 'soon' }])
  assert.equal(missing(when, broken), true)
})
