// The actual RunResult markup must let grid items shrink and leave full text available (#684).
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import type { TaskRunResult } from '../src/lib/types.ts'

test('run output cards can shrink and expose their full text', async () => {
  // Load the real TSX component and its aliases with the existing Vite config; no browser or engine needed.
  const server = await createServer({
    root: fileURLToPath(new URL('..', import.meta.url)),
    configFile: fileURLToPath(new URL('../vite.web.config.ts', import.meta.url)),
    server: { middlewareMode: true, watch: null, hmr: false },
    appType: 'custom',
    logLevel: 'error'
  })
  try {
    const { RunResult } = await server.ssrLoadModule('/src/features/tasks/detail/RunHistory.tsx')
    const filename = 'outputs/' + 'long-training-plan-'.repeat(30) + 'report.xlsx'
    const url = 'https://example.test/' + 'training-plan-'.repeat(30)
    const description = 'Full training plan description'
    const file = { filename, description }
    const link = { url, description }
    for (const result of [
      { files_created: [file], links_created: [], links_found: [] },
      { files_created: [], links_created: [], links_found: [link] },
      { files_created: [file], links_created: [link], links_found: [] }
    ]) {
      const data: TaskRunResult = { summary: '', tools_used: [], ...result }
      const markup = renderToStaticMarkup(
        createElement(QueryClientProvider, { client: new QueryClient() }, createElement(RunResult, { result: data }))
      )
      const cardClass = (heading: string) =>
        markup.match(new RegExp('<div class="([^"]+)"><div class="[^"]+">' + heading + '</div>'))?.[1]?.split(' ') ?? []
      if (result.files_created.length) {
        assert.ok(cardClass('Files created').includes('min-w-0'), 'files card must be able to shrink')
        assert.ok(markup.includes('title="' + filename + '"'), 'full filename remains available')
      }
      if (result.links_created.length || result.links_found.length) {
        assert.ok(cardClass('Links').includes('min-w-0'), 'links card must be able to shrink')
        assert.ok(markup.includes('title="' + url + '"'), 'full URL remains available')
        assert.ok(markup.includes('title="' + description + '"'), 'full link label remains available')
      }
    }
  } finally {
    await server.close()
  }
})
