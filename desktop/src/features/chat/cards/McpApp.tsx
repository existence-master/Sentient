/** An MCP server's own page for a tool's result (MCP Apps, #190). */
import { IconPlugConnected } from '@tabler/icons-react'
import { useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { useParams } from 'react-router'
import { qk } from '@/hooks/queryKeys'
import { useMcpServers } from '@/hooks/integrations'
import { useIsDark } from '@/hooks/useIsDark'
import { api } from '@/lib/api'
import type { ToolCallView } from '@/lib/chatFold'
import { answerApp, hostContext, sendResult, toolResult, type AppHost } from './appHost'
import { CardFrame, type FrameHandle } from './CardFrame'
import { useLinkAsk } from './LinkAsk'

const MAX_HEIGHT = 640

export function McpApp({ tool }: { tool: ToolCallView }) {
  const { sessionId } = useParams()
  const servers = useMcpServers()
  const has = !!servers.data?.some((s) => s.status === 'connected' && s.tools.some((t) => t.name === tool.name && t.app))
  const page = useQuery({ queryKey: qk.integrations.mcpApp(tool.name), queryFn: () => api.cards.app(tool.name), enabled: has, staleTime: 60_000, retry: false, networkMode: 'always' })
  // Other addresses need a new frame. Only the window may decide that: the old one never gets the page a second time.
  const access = JSON.stringify([page.data?.connect, page.data?.resources])
  const dark = useIsDark()
  const frame = useRef<FrameHandle>(null)
  const ready = useRef(false)
  const [height, setHeight] = useState(240)
  const link = useLinkAsk(page.data?.server ?? 'The app')
  const ended = tool.status === 'done' || tool.status === 'error'
  // the chat keeps what the model read: shortened, without pictures. The page gets the server's own answer.
  const whole = useQuery({
    queryKey: qk.integrations.mcpAppResult(sessionId, tool.name, tool.callId),
    queryFn: () => api.cards.appResult(tool.name, tool.callId, sessionId),
    enabled: !!page.data && ended,
    staleTime: Infinity,
    retry: false,
    networkMode: 'always' // the engine is on this computer
  })
  const result = !ended || whole.isPending ? undefined : (whole.data ?? toolResult(tool.result ?? null))
  const latest = useRef(result)
  latest.current = result

  const host: AppHost = {
    version: '3',
    dark,
    toolName: tool.name,
    arguments: tool.arguments ?? {},
    result: () => latest.current,
    send: (m) => frame.current?.post(m),
    resize: (h) => setHeight(Math.min(MAX_HEIGHT, Math.max(40, Math.ceil(h)))),
    callTool: (name, args) => api.cards.appCall(tool.name, name, args),
    openLink: link.ask
  }
  const now = useRef(host)
  now.current = host
  const done = result !== undefined
  useEffect(() => {
    ready.current = false // the new frame's page says when it is
  }, [access])
  useEffect(() => {
    if (ready.current && done) sendResult(now.current)
  }, [done, whole.data])
  useEffect(() => {
    if (ready.current) frame.current?.post({ jsonrpc: '2.0', method: 'ui/notifications/host-context-changed', params: hostContext(dark) })
  }, [dark])

  if (!page.data || tool.status === 'denied' || tool.status === 'cancelled' || tool.status === 'awaiting_approval') return null
  return (
    <figure className={page.data.border ? 'overflow-hidden rounded-xl border border-border bg-surface' : 'overflow-hidden'}>
      <figcaption className="flex items-center gap-2 border-b border-border px-3.5 py-1.5 text-xs text-fg-subtle">
        <IconPlugConnected size={14} stroke={1.75} className="shrink-0" />
        <span className="truncate">From {page.data.server}</span>
      </figcaption>
      <CardFrame
        key={access}
        ref={frame}
        page={page.data.html}
        title={`From ${page.data.server}`}
        height={height}
        connect={page.data.connect}
        resources={page.data.resources}
        onMessage={(data) => void answerApp(data, now.current).then((yes) => { if (yes) ready.current = true })}
      />
      {link.bar}
    </figure>
  )
}
