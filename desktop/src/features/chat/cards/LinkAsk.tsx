/** A page in a frame wants to open a link (#190). It can ask without a click, and an address can carry what it knows, so
 *  the user sees the whole address first. */
import { useRef, useState } from 'react'
import { Button } from '@/components/ui'
import { getBridge } from '@/lib/bridge'

interface Asked {
  url: string
  answer: (yes: boolean) => void
}

export function useLinkAsk(who: string) {
  const [link, setLink] = useState<Asked | null>(null)
  const open = useRef<Asked | null>(null)
  const show = (next: Asked | null) => setLink((open.current = next))
  const ask = (url: string): Promise<boolean> =>
    new Promise((resolve) => {
      if (open.current) resolve(false) // one question at a time
      else show({ url, answer: resolve })
    })
  const answer = (yes: boolean) => {
    if (yes && link) void getBridge().openExternal(link.url)
    link?.answer(yes)
    show(null)
  }
  const bar = link && (
    <div role="alert" className="flex items-center gap-2 border-t border-border px-3.5 py-2 text-sm">
      <span className="max-h-24 min-w-0 flex-1 overflow-y-auto break-all text-fg-muted">
        {who} wants to open {link.url}
      </span>
      <Button size="sm" variant="ghost" onClick={() => answer(false)}>
        Don't open
      </Button>
      <Button size="sm" variant="secondary" onClick={() => answer(true)}>
        Open
      </Button>
    </div>
  )
  return { ask, bar }
}
