import assert from 'node:assert/strict'
import { test } from 'node:test'
import { PREVIEW_RE, versionLabel } from '../src/features/files/preview.ts'

test('files Sentient makes have a preview, programs and archives open in their app', () => {
  for (const name of ['a.docx', 'sub/b c.XLSX', 'd.pptx', 'e.pdf', 'f.html', 'g.md', 'h.csv', 'i.png']) assert.ok(PREVIEW_RE.test(name), name)
  for (const name of ['a.zip', 'b.exe', 'c.doc', 'pdf', 'd.docx.zip', 'e.svg']) assert.ok(!PREVIEW_RE.test(name), name)
})

test('versions count up from the oldest', () => {
  assert.equal(versionLabel(0, 3), 'Version 3') // the newest one kept is first in the list
  assert.equal(versionLabel(2, 3), 'Version 1')
  assert.equal(versionLabel(-1, 3), 'Now')
})
