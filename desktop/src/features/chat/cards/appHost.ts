/**
 * The window's side of MCP Apps (#190): what a server's page may ask for. The page is another program's, so it gets the
 * tool's own arguments and result, look-ups on its own server, and links the user agrees to. Nothing else is answered.
 * https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx
 */
export const APPS_VERSION = '2026-01-26'

export interface AppHost {
  version: string
  dark: boolean
  toolName: string
  arguments: Record<string, unknown>
  /** The tool's result in MCP's own form, or undefined while it runs. */
  result: () => object | undefined
  send: (message: object) => void
  resize: (height: number) => void
  callTool: (name: string, args: Record<string, unknown>) => Promise<object>
  /** Resolves to false when the user says no. */
  openLink: (url: string) => Promise<boolean>
}

const record = (v: unknown): Record<string, unknown> => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {})

/** A stored result (`{content: text, structured?}` or `{error}`) as the page expects it, when the server's own answer wasn't kept. */
export function toolResult(stored: unknown): object {
  const r = record(stored)
  const text = typeof stored === 'string' ? stored : typeof r.error === 'string' ? r.error : typeof r.content === 'string' ? r.content : JSON.stringify(stored ?? null)
  let structured: unknown = r.structured
  if (structured === undefined) {
    try {
      structured = JSON.parse(text)
    } catch {
      structured = undefined
    }
  }
  return {
    content: [{ type: 'text', text }],
    ...(structured && typeof structured === 'object' && !Array.isArray(structured) ? { structuredContent: structured } : {}),
    ...(r.error ? { isError: true } : {})
  }
}

export function hostContext(dark: boolean): object {
  return {
    theme: dark ? 'dark' : 'light',
    displayMode: 'inline',
    availableDisplayModes: ['inline'],
    platform: 'desktop',
    locale: navigator.language,
    timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone
  }
}

export function sendResult(host: AppHost): void {
  const result = host.result()
  if (result !== undefined) host.send({ jsonrpc: '2.0', method: 'ui/notifications/tool-result', params: result })
}

/** One message from the page. Returns true once it is ready for updates. */
export async function answerApp(data: unknown, host: AppHost): Promise<boolean> {
  const m = record(data)
  if (m.jsonrpc !== '2.0' || typeof m.method !== 'string') return false
  const params = record(m.params)
  if (m.id === undefined) {
    if (m.method === 'ui/notifications/size-changed') {
      if (typeof params.height === 'number' && Number.isFinite(params.height)) host.resize(params.height)
    } else if (m.method === 'ui/notifications/initialized') {
      host.send({ jsonrpc: '2.0', method: 'ui/notifications/tool-input', params: { arguments: host.arguments } })
      sendResult(host)
      return true
    }
    return false
  }
  const reply = (result: object): void => host.send({ jsonrpc: '2.0', id: m.id, result })
  const refuse = (code: number, message: string): void => host.send({ jsonrpc: '2.0', id: m.id, error: { code, message } })
  try {
    if (m.method === 'ui/initialize') {
      reply({
        protocolVersion: APPS_VERSION,
        hostInfo: { name: 'Sentient', version: host.version },
        hostCapabilities: { openLinks: {}, serverTools: {} },
        hostContext: hostContext(host.dark)
      })
    } else if (m.method === 'ping') {
      reply({})
    } else if (m.method === 'ui/request-display-mode') {
      reply({ mode: 'inline' })
    } else if (m.method === 'ui/open-link') {
      const url = typeof params.url === 'string' && /^https?:\/\//i.test(params.url) ? params.url : ''
      if (url && (await host.openLink(url))) reply({})
      else refuse(-32000, 'The link was not opened.')
    } else if (m.method === 'tools/call' && typeof params.name === 'string') {
      reply(await host.callTool(params.name, record(params.arguments)))
    } else {
      refuse(-32601, 'Sentient does not offer this.')
    }
  } catch (e) {
    refuse(-32000, e instanceof Error ? e.message : 'It did not work.')
  }
  return false
}
