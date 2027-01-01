import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { test } from 'node:test'
import { byCategory, fillPrompt, missingBlanks, promptParts, startValues } from '../src/features/tasks/gallery/prompt.ts'
import type { TaskTemplate } from '../src/lib/types.ts'

const folder = new URL('../../sentient/tasks/templates/', import.meta.url)
const bundled: TaskTemplate[] = readdirSync(folder)
  .map((f) => JSON.parse(readFileSync(new URL(f, folder), 'utf8')))
  .map((t) => ({ blanks: [], needs: [], ...t }))

test('a ready task reads as one sentence once its blanks are filled', () => {
  for (const t of bundled) {
    const values = { ...Object.fromEntries(t.blanks.map((b) => [b.id, b.example ?? 'x'])), ...Object.fromEntries(t.blanks.filter((b) => b.value).map((b) => [b.id, b.value ?? ''])) }
    assert.deepEqual(missingBlanks(t, values), [])
    assert.ok(!/[{}]/.test(fillPrompt(t.prompt, values)), t.id)
  }
})

test('what was typed goes in as it is', () => {
  assert.equal(fillPrompt('Check {link} every {hours} hours', { link: ' {hours} $& ', hours: '3' }), 'Check {hours} $& every 3 hours')
  assert.deepEqual(promptParts('Check {link}.'), [{ text: 'Check ' }, { blank: 'link' }, { text: '.' }])
})

test('blanks without a value have to be filled in first', () => {
  const t = bundled.find((x) => x.id === 'page-watch')!
  assert.deepEqual(startValues(t), { link: '', hours: '3' })
  assert.deepEqual(missingBlanks(t, startValues(t)), ['link'])
  assert.deepEqual(missingBlanks(t, { link: '  ', hours: '' }), ['link', 'hours'])
})

test('sections keep the order of their first task', () => {
  const items = ['b', 'a', 'b'].map((category, i) => ({ ...bundled[0]!, id: String(i), category }))
  assert.deepEqual(byCategory(items).map(([c, l]) => [c, l.map((t) => t.id)]), [['b', ['0', '2']], ['a', ['1']]])
})
