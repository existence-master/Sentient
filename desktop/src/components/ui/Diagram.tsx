/** A ```mermaid block as a picture (#190). An image can't run or load anything, whatever the text says. */
import { IconCode, IconSchema } from '@tabler/icons-react'
import { useEffect, useState, type ReactNode } from 'react'
import { useIsDark } from '@/hooks/useIsDark'

let count = 0

async function draw(text: string, dark: boolean): Promise<{ src: string; width: number }> {
  const { default: mermaid } = await import('mermaid')
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'strict',
    suppressErrorRendering: true, // a mistake in the text shows the text, not a drawing of an error
    theme: dark ? 'dark' : 'neutral',
    fontFamily: '"Segoe UI", system-ui, sans-serif' // the app's own font isn't there inside a picture
  })
  const { svg, width, height } = await mermaid.render(`diagram-${++count}`, text)
  const root = new DOMParser().parseFromString(svg, 'image/svg+xml').documentElement
  if (!width || !height || root.localName !== 'svg') throw new Error('no picture')
  root.setAttribute('width', String(width))
  root.setAttribute('height', String(height))
  return { src: `data:image/svg+xml;charset=utf-8,${encodeURIComponent(new XMLSerializer().serializeToString(root))}`, width }
}

/** `children` is the code block, shown while it is drawn, when it can't be, and on request. */
export function Diagram({ text, children }: { text: string; children: ReactNode }) {
  const dark = useIsDark()
  const [picture, setPicture] = useState<{ src: string; width: number } | null>(null)
  const [code, setCode] = useState(false)
  useEffect(() => {
    let gone = false
    draw(text, dark).then(
      (p) => !gone && setPicture(p),
      () => !gone && setPicture(null)
    )
    return () => {
      gone = true
    }
  }, [text, dark])
  if (!picture) return children
  return (
    <div className="space-y-1.5">
      {code ? (
        children
      ) : (
        <div className="overflow-x-auto rounded-xl border border-border bg-surface p-4">
          <img src={picture.src} alt="Diagram" style={{ width: picture.width, maxWidth: picture.width > 1400 ? undefined : '100%' }} className="mx-auto" />
        </div>
      )}
      <button type="button" onClick={() => setCode((c) => !c)} className="flex items-center gap-1 rounded px-1 text-2xs text-fg-subtle transition-colors hover:text-fg">
        {code ? <IconSchema size={12} /> : <IconCode size={12} />}
        {code ? 'Show the diagram' : 'Show the text'}
      </button>
    </div>
  )
}
