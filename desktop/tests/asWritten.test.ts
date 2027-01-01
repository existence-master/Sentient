import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import ReactMarkdown from 'react-markdown'
import { readingOptions } from '../src/components/ui/asWritten.ts'

// the very settings the Markdown component uses
const html = (children: string, asWritten = true) =>
  renderToStaticMarkup(createElement(ReactMarkdown, { ...readingOptions(asWritten), children }))

test('a title in stars is in italics, also inside bold', () => {
  assert.equal(html('Reads *Dune* and **loves *Dune***, spent *$5*'), '<p>Reads <em>Dune</em> and <strong>loves <em>Dune</em></strong>, spent <em>$5</em></p>')
})

test('text that looks like HTML is shown, never run', () => {
  assert.equal(html('Writes std::vector<int> and `<b>`'), '<p>Writes std::vector&lt;int&gt; and <code>&lt;b&gt;</code></p>')
  assert.ok(!html('<script>alert(1)</script>\n\n<img src="https://example.org/x.png">').includes('<script'))
  assert.ok(!html('<img src="https://example.org/x.png">').includes('<img'))
})

test('a picture from the web is never loaded', () => {
  const text = 'Hi ![x](https://example.org/x.png)'
  assert.ok(!html(text).includes('example.org'))
  assert.ok(html(text, false).includes('example.org')) // other places may
})

test('file names and plain arithmetic stay as they are', () => {
  assert.equal(html('Uses *.py, my_file.txt and 5 * 3'), '<p>Uses *.py, my_file.txt and 5 * 3</p>')
})
