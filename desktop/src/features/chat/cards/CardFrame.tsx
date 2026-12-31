/** A page that isn't trusted, in a frame of its own (#190): no network, no window, no storage. */
import { useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react'
import { api } from '@/lib/api'

export interface FrameHandle {
  post: (message: object) => void
}

export function CardFrame({
  page,
  title,
  height,
  connect,
  resources,
  eager,
  onMessage,
  onLeft,
  ref
}: {
  page: string
  title: string
  height: number
  connect?: string[]
  resources?: string[]
  /** Loads even when scrolled out of view: the assistant waits for it. */
  eager?: boolean
  onMessage: (data: unknown) => void
  /** It is closed: it tried to go to another page (`moved`), which it can't, or it stopped answering. */
  onLeft?: (moved: boolean) => void
  ref?: Ref<FrameHandle>
}) {
  const frame = useRef<HTMLIFrameElement>(null)
  const [left, setLeft] = useState<'moved' | 'stuck' | null>(null)
  const now = useRef({ page, onMessage, onLeft })
  now.current = { page, onMessage, onLeft }
  // Another origin on purpose, so "*": what is sent is the page itself, its own arguments and its own results.
  const post = (message: object) => frame.current?.contentWindow?.postMessage(message, '*')
  useImperativeHandle(ref, () => ({ post }), [])
  const watch = useRef(() => {})
  useEffect(() => {
    let given = false
    let asking: ReturnType<typeof setInterval> | undefined
    let missed = 0
    let moved = false
    // Asks for ten seconds whether the page is still there. It counts questions, not time: a hidden window's timers are slow.
    watch.current = () => {
      if (!given) return
      clearInterval(asking)
      let asked = missed = 0
      asking = setInterval(() => {
        if (missed >= 4) {
          setLeft(moved ? 'moved' : 'stuck')
          now.current.onLeft?.(moved)
        }
        if (missed >= 4 || asked >= 10) return clearInterval(asking)
        asked++
        missed++
        post({ sentientPing: true })
      }, 1000)
    }
    const listen = (e: MessageEvent) => {
      if (!frame.current || e.source !== frame.current.contentWindow) return
      if (e.data?.sentientFrame === 'ready') {
        if (!given) post({ sentientPage: now.current.page })
        given = true
      } else if (e.data?.sentientFrame === 'leaving') {
        moved = true
        watch.current()
      } else if (e.data?.sentientFrame === 'here') missed = 0
      else now.current.onMessage(e.data)
    }
    window.addEventListener('message', listen)
    return () => {
      clearInterval(asking)
      window.removeEventListener('message', listen)
    }
  }, [])
  if (left) return <p className="px-3.5 py-3 text-sm text-fg-muted">{left === 'moved' ? 'This tried to open another page' : 'This stopped answering'}, so I closed it.</p>
  return (
    <iframe
      ref={frame}
      title={title}
      src={api.cards.frameUrl(connect, resources)}
      // forms may run their own code; the frame's policy still lets them send nowhere
      sandbox="allow-scripts allow-forms"
      referrerPolicy="no-referrer"
      onLoad={() => watch.current()}
      loading={eager ? 'eager' : 'lazy'}
      style={{ height }}
      className="block w-full border-0"
    />
  )
}
