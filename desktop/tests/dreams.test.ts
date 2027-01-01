import assert from 'node:assert/strict'
import { test } from 'node:test'
import { dreamChangeNote, dreamUndoMessage } from '../src/features/usermodel/dreamChanges.ts'
import type { DreamChange } from '../src/lib/types.ts'

const change = (kind: DreamChange['kind'], others: string[]): DreamChange => ({
  id: 1, kind, fact_id: 1, text: 'Maya lives in Mumbai', others, undone_at: null, can_undo: true, reason: null
})

test('a change says what it did in plain words', () => {
  assert.equal(dreamChangeNote(change('merged', ['one', 'two'])), 'Merged from “one”, “two”')
  assert.equal(dreamChangeNote(change('contradiction', ['Maya lives in Pune'])), 'Replaced “Maya lives in Pune”')
  assert.match(dreamChangeNote(change('language', ['x'])), /another language/)
  assert.match(dreamChangeNote(change('promoted', [])), /long term/)
})

test('an undo says what stayed and why', () => {
  assert.deepEqual(dreamUndoMessage({ undone: 1, skipped: [] }), { title: 'Undid 1 change', description: undefined })
  assert.equal(dreamUndoMessage({ undone: 2, skipped: [{ id: 3, reason: 'changed' }] }).description, '1 stayed, because the memory changed or faded since that night.')
  assert.equal(dreamUndoMessage({ undone: 0, skipped: [{ id: 3, reason: 'expired' }] }).title, 'Nothing was undone')
})
