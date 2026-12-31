/** A page that isn't trusted, in a frame of its own (#190): no network, no window, no storage. */
import { useEffect, useImperativeHandle, useRef, type Ref } from 'react'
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
  ref?: Ref<FrameHandle>
}) {
  const frame = useRef<HTMLIFrameElement>(null)
  const now = useRef({ page, onMessage })
  now.current = { page, onMessage }
  // Another origin on purpose, so "*": what is sent is the page itself, its own arguments and its own results.
  const post = (message: object) => frame.current?.contentWindow?.postMessage(message, '*')
  useImperativeHandle(ref, () => ({ post }), [])
  useEffect(() => {
    let given = false
    const listen = (e: MessageEvent) => {
      if (!frame.current || e.source !== frame.current.contentWindow) return
      if (e.data?.sentientFrame === 'ready') {
        if (!given) post({ sentientPage: now.current.page })
        given = true
      } else now.current.onMessage(e.data)
    }
    window.addEventListener('message', listen)
    return () => window.removeEventListener('message', listen)
  }, [])
  return (
    <iframe
      ref={frame}
      title={title}
      src={api.cards.frameUrl(connect, resources)}
      // forms may run their own code; the frame's policy still lets them send nowhere
      sandbox="allow-scripts allow-forms"
      referrerPolicy="no-referrer"
      loading={eager ? 'eager' : 'lazy'}
      style={{ height }}
      className="block w-full border-0"
    />
  )
}
