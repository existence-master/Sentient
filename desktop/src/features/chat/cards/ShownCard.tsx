/** `show_card` (#190): a small page the assistant wrote. How it went goes back to the assistant. */
import { IconLayoutCards } from '@tabler/icons-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useParams } from 'react-router'
import { api } from '@/lib/api'
import type { ToolCallView } from '@/lib/chatFold'
import { useIsDark } from '@/hooks/useIsDark'
import { asRecord } from './bits'
import { CardFrame, type FrameHandle } from './CardFrame'
import { cardLook, cardPage } from './cardPage'
import { useLinkAsk } from './LinkAsk'

const MAX_HEIGHT = 560

function look(dark: boolean): string {
  const css = getComputedStyle(document.documentElement)
  const v = (name: string) => css.getPropertyValue(name).trim()
  return cardLook({ dark, fg: v('--fg'), muted: v('--fg-muted'), accent: v('--accent'), border: v('--border-strong'), surface: v('--elevated') })
}

export function ShownCard({ tool }: { tool: ToolCallView }) {
  const { sessionId } = useParams()
  const html = tool.arguments.html
  const title = typeof tool.arguments.title === 'string' && tool.arguments.title.trim() ? tool.arguments.title : 'Card' // not checked yet while it runs
  const dark = useIsDark()
  const frame = useRef<FrameHandle>(null)
  const [height, setHeight] = useState(120)
  const [failed, setFailed] = useState(false)
  const link = useLinkAsk('This card')
  const waiting = useRef(tool.status !== 'done') // the assistant waits to hear how it went
  const live = useRef(tool.status !== 'done')
  // only the first look goes into the page: a new one would start the card again
  const page = useMemo(() => cardPage(String(html ?? ''), look(dark)), [html]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => frame.current?.post({ sentientLook: look(dark) }), [dark])

  const onMessage = (data: unknown) => {
    const m = asRecord<{ height?: number; ready?: boolean; errors?: string[]; open?: string }>((data as { sentientCard?: unknown } | null)?.sentientCard)
    if (!m) return
    if (typeof m.height === 'number') setHeight(Math.min(MAX_HEIGHT, Math.max(40, m.height)))
    if (typeof m.open === 'string' && /^https?:\/\//i.test(m.open)) void link.ask(m.open)
    if (!Array.isArray(m.errors)) return
    if (m.ready) frame.current?.post({ sentientLook: look(dark) }) // light or dark may have changed while it loaded
    if (m.ready ? live.current : m.errors.length) void api.cards.report(tool.callId, sessionId, m.errors.map(String)).catch(() => {})
    if (m.ready && live.current && m.errors.length) setFailed(true)
    if (m.ready) waiting.current = false
  }

  const onLeft = (moved: boolean) => {
    const why = moved ? 'The card tried to go to another page. It can only show what is in its html.' : 'The card stopped answering. Look for a loop that never ends.'
    void api.cards.report(tool.callId, sessionId, [why]).catch(() => {})
    if (waiting.current) setFailed(true)
  }

  if (failed) return null
  return (
    <figure className="overflow-hidden rounded-xl border border-border bg-surface">
      <figcaption className="flex items-center gap-2 border-b border-border px-3.5 py-2 text-sm font-medium text-fg">
        <IconLayoutCards size={15} stroke={1.75} className="shrink-0 text-fg-subtle" />
        <span className="truncate">{title}</span>
      </figcaption>
      <CardFrame ref={frame} page={page} title={title} height={height} eager={live.current} onMessage={onMessage} onLeft={onLeft} />
      {link.bar}
    </figure>
  )
}
