import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  canOpenExternalUrl,
  contextMenuItems,
  isAppDocumentUrl,
  preferredSpellCheckerLanguages,
  type ContextMenuInput
} from '../electron/main/context-menu-logic.ts'

const main = 'file:///opt/Sentient/resources/app.asar/out/renderer/index.html'
const ask = 'file:///opt/Sentient/resources/app.asar/out/renderer/ask.html'
const flags = { canUndo: true, canRedo: false, canCut: false, canCopy: false, canPaste: true, canSelectAll: true }
const input = (patch: Partial<ContextMenuInput> = {}): ContextMenuInput => ({
  frameURL: main + '#/chat',
  isEditable: false,
  selectionText: '',
  linkURL: '',
  misspelledWord: '',
  dictionarySuggestions: [],
  spellcheckEnabled: false,
  formControlType: 'none',
  editFlags: flags,
  ...patch
})
const labels = (params: ContextMenuInput, appURL = main) =>
  contextMenuItems(params, appURL).map((item) => item.kind === 'separator' ? '|' : item.label)

const editing = ['Undo', 'Redo', 'Cut', 'Copy', 'Paste', 'Paste as plain text', 'Select all']

test('editable contexts show all seven edit actions and obey every edit flag', () => {
  const items = contextMenuItems(input({ isEditable: true }), main)
  assert.deepEqual(items, [
    { kind: 'edit', command: 'undo', label: 'Undo', enabled: true },
    { kind: 'edit', command: 'redo', label: 'Redo', enabled: false },
    { kind: 'edit', command: 'cut', label: 'Cut', enabled: false },
    { kind: 'edit', command: 'copy', label: 'Copy', enabled: false },
    { kind: 'edit', command: 'paste', label: 'Paste', enabled: true },
    { kind: 'edit', command: 'pasteAndMatchStyle', label: 'Paste as plain text', enabled: true },
    { kind: 'edit', command: 'selectAll', label: 'Select all', enabled: true }
  ])
  const unavailable = Object.fromEntries(Object.keys(flags).map((flag) => [flag, false])) as typeof flags
  assert.ok(contextMenuItems(input({ isEditable: true, editFlags: unavailable }), main).every((item) => item.kind === 'edit' && !item.enabled))
})

test('misspellings have up to five suggestions and add to dictionary before edit actions', () => {
  const params = input({
    isEditable: true,
    spellcheckEnabled: true,
    misspelledWord: 'helo',
    dictionarySuggestions: ['hello', 'help', 'held', 'helm', 'hero', 'sixth']
  })
  const items = contextMenuItems(params, main)
  assert.deepEqual(items.slice(0, 7), [
    ...['hello', 'help', 'held', 'helm', 'hero'].map((word) => ({ kind: 'suggestion', label: word, word })),
    { kind: 'dictionary', label: 'Add to dictionary', word: 'helo' },
    { kind: 'separator' }
  ])
  assert.deepEqual(labels(params), ['hello', 'help', 'held', 'helm', 'hero', 'Add to dictionary', '|', ...editing])
})

test('a misspelling without suggestions still offers its dictionary action', () => {
  assert.deepEqual(labels(input({ isEditable: true, spellcheckEnabled: true, misspelledWord: 'bonjourr' })), [
    'Add to dictionary', '|', ...editing
  ])
})

test('only actual misspellings offer spelling actions; non-editable spots and password fields do not', () => {
  const patch = { misspelledWord: 'secret', dictionarySuggestions: ['secrets'], spellcheckEnabled: true }
  assert.deepEqual(labels(input(patch)), [])
  assert.deepEqual(labels(input({ isEditable: true, spellcheckEnabled: false })), editing)
  // Electron 44.13 can report spellcheckEnabled=false even with real native suggestions.
  assert.deepEqual(labels(input({ ...patch, isEditable: true, spellcheckEnabled: false })), [
    'secrets', 'Add to dictionary', '|', ...editing
  ])
  assert.deepEqual(labels(input({ ...patch, isEditable: true, formControlType: 'input-password' })), editing)
})

test('selected text outside an editor offers only Copy, even with whitespace selected', () => {
  const params = input({ selectionText: ' ', editFlags: { ...flags, canCopy: true } })
  assert.deepEqual(contextMenuItems(params, main), [{ kind: 'edit', label: 'Copy', command: 'copy', enabled: true }])
  assert.deepEqual(contextMenuItems(input({ selectionText: 'selected' }), main), [{ kind: 'edit', label: 'Copy', command: 'copy', enabled: false }])
  assert.deepEqual(labels(input()), [])
})

test('links use the existing open-link policy and copy the original target, not its label', () => {
  for (const url of ['https://example.test/a?x=1', 'http://example.test/', 'mailto:example@example.test', 'HTTPS://example.test/']) {
    assert.equal(canOpenExternalUrl(url), true)
    assert.deepEqual(contextMenuItems(input({ linkURL: url }), main), [
      { kind: 'copy-link', label: 'Copy link', url },
      { kind: 'open-link', label: 'Open link', url }
    ])
  }
  for (const url of ['file:///etc/passwd', 'javascript:alert(1)', 'data:text/html,hello', 'tel:+1234', 'obsidian://open', 'blob:https://example.test/id']) {
    assert.equal(canOpenExternalUrl(url), false)
    assert.deepEqual(contextMenuItems(input({ linkURL: url }), main), [{ kind: 'copy-link', label: 'Copy link', url }])
  }
})

test('link and selection/edit groups combine without duplicate copy or stray separators', () => {
  const linkURL = 'https://example.test/'
  assert.deepEqual(labels(input({ selectionText: 'link', linkURL })), ['Copy', '|', 'Copy link', 'Open link'])
  assert.deepEqual(labels(input({ isEditable: true, selectionText: 'link', linkURL })), [
    ...editing, '|', 'Copy link', 'Open link'
  ])
})

test('only the exact application document is eligible, including hash routing', () => {
  const dev = 'http://localhost:5199/'
  assert.equal(isAppDocumentUrl(main + '#/tasks/demo-completed?tab=runs', main), true)
  assert.equal(isAppDocumentUrl('http://localhost:5199/#/chat', dev), true)
  for (const url of ['', 'about:blank', 'data:text/html,card', 'http://127.0.0.1:7777/cards/frame?token=x', 'file:///opt/other/index.html', ask, main + '.evil']) {
    assert.deepEqual(contextMenuItems(input({ frameURL: url, isEditable: true, linkURL: 'https://example.test/' }), main), [])
  }
  for (const url of ['http://localhost:5199.evil.test/', 'http://localhost:51990/', 'http://localhost:5199/card', 'http://localhost:5199/?extra=true']) {
    assert.equal(isAppDocumentUrl(url, dev), false)
  }
})

test('Ask has the same menu on its own exact document, not on a child or main-window URL', () => {
  assert.deepEqual(labels(input({ frameURL: ask, isEditable: true }), ask), editing)
  assert.deepEqual(labels(input({ frameURL: main, isEditable: true }), ask), [])
  assert.deepEqual(labels(input({ frameURL: 'http://localhost:5199/ask.html', isEditable: true }), 'http://localhost:5199/ask.html'), editing)
})

test('system language preferences match supported dictionaries in order and without duplicates', () => {
  const available = ['en-US', 'en-GB', 'fr', 'de', 'es']
  assert.deepEqual(preferredSpellCheckerLanguages(['en-GB', 'fr-FR', 'EN-gb', 'de-DE', 'ja-JP'], available, ['en-US']), ['en-GB', 'fr', 'de'])
  assert.deepEqual(preferredSpellCheckerLanguages(['es-MX', 'en'], available, ['en-US']), ['es', 'en-US'])
  assert.deepEqual(preferredSpellCheckerLanguages(['ja-JP'], available, ['en-US']), [])
  assert.deepEqual(preferredSpellCheckerLanguages(['en-US', 'en', 'fr-FR', 'fr'], ['en', 'en-US', 'fr', 'fr-FR'], ['en-US']), ['en-US', 'fr-FR'])
  assert.deepEqual(preferredSpellCheckerLanguages(['en', 'en-US', 'en-GB'], ['en', 'en-US', 'en-GB'], ['en-US']), ['en-US', 'en-GB'])
})
