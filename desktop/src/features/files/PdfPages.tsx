import type { PDFDocumentLoadingTask, PDFDocumentProxy } from 'pdfjs-dist'
import { useEffect, useRef, useState } from 'react'
import { Spinner } from '@/components/ui'

const MAX_PAGES = 60

/** pdf.js, loaded only when a PDF is opened. Its worker runs in the window itself: `file://` pages can't start one. */
async function pdfjs() {
  const [lib, worker] = await Promise.all([import('pdfjs-dist'), import('pdfjs-dist/build/pdf.worker.mjs')])
  ;(globalThis as { pdfjsWorker?: unknown }).pdfjsWorker = worker
  return lib
}

/** Every page of a PDF, one below the other, each drawn when it comes near the visible part. */
export function PdfPages({ data, onNote }: { data: ArrayBuffer; onNote: (note: string | null) => void }) {
  const [doc, setDoc] = useState<PDFDocumentProxy | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let gone = false
    let task: PDFDocumentLoadingTask | null = null
    setDoc(null)
    setFailed(false)
    void (async () => {
      try {
        const lib = await pdfjs()
        if (gone) return
        task = lib.getDocument({ data: data.slice(0), useWasm: false, enableXfa: false })
        const opened = await task.promise
        if (gone) return
        setDoc(opened)
        onNote(opened.numPages > MAX_PAGES ? `Only the first ${MAX_PAGES} pages are shown.` : null)
      } catch {
        if (!gone) setFailed(true)
      }
    })()
    return () => {
      gone = true
      void task?.destroy()
    }
  }, [data, onNote])

  if (failed) return <p className="p-8 text-center text-sm text-fg-muted">This PDF couldn't be shown here. Open it in its app instead.</p>
  if (!doc) return <div className="flex justify-center p-10"><Spinner /></div>
  return (
    <div className="space-y-3 p-4">
      {Array.from({ length: Math.min(doc.numPages, MAX_PAGES) }, (_, i) => (
        <PdfPage key={i} doc={doc} number={i + 1} />
      ))}
    </div>
  )
}

function PdfPage({ doc, number }: { doc: PDFDocumentProxy; number: number }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [ratio, setRatio] = useState(1.414)

  useEffect(() => {
    const el = canvas.current
    if (!el) return
    let stop: (() => void) | null = null
    let gone = false
    const draw = async () => {
      try {
        const page = await doc.getPage(number)
        if (gone) return
        const base = page.getViewport({ scale: 1 })
        setRatio(base.height / base.width)
        const viewport = page.getViewport({ scale: (el.clientWidth * Math.min(window.devicePixelRatio || 1, 2)) / base.width })
        el.width = Math.ceil(viewport.width)
        el.height = Math.ceil(viewport.height)
        const task = page.render({ canvas: el, viewport })
        stop = () => task.cancel()
        await task.promise
      } catch {
        // closed while it was drawn, or one damaged page: the others still show
      }
    }
    const seen = new IntersectionObserver(
      (entries) => {
        if (!entries.some((e) => e.isIntersecting)) return
        seen.disconnect()
        void draw()
      },
      { rootMargin: '600px' }
    )
    seen.observe(el)
    return () => {
      gone = true
      seen.disconnect()
      stop?.()
    }
  }, [doc, number])

  return (
    <canvas
      ref={canvas}
      role="img"
      aria-label={`Page ${number}`}
      style={{ aspectRatio: `1 / ${ratio}` }}
      className="mx-auto block w-full max-w-[820px] rounded-sm bg-white shadow-soft"
    />
  )
}
