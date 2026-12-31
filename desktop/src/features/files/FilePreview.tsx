import { useQuery, useQueryClient } from '@tanstack/react-query'
import { IconCheck, IconExternalLink, IconHistory } from '@tabler/icons-react'
import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import { toast } from 'sonner'
import {
  Button,
  Dialog,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger,
  Spinner
} from '@/components/ui'
import { qk } from '@/hooks/queryKeys'
import { api, ApiError } from '@/lib/api'
import type { FilePreview as Preview } from '@/lib/types'
import { formatBytes, formatDateTime } from '@/lib/utils'
import { fileBase, openInApp } from '../chat/files'
import { usePreview, versionLabel } from './preview'

const PdfPages = lazy(() => import('./PdfPages').then((m) => ({ default: m.PdfPages })))

/** Shows a file Sentient made, with its earlier versions (#183). Mounted once, in the main window. */
export function FilePreviewHost() {
  const name = usePreview((s) => s.name)
  const close = usePreview((s) => s.close)
  const [shown, setShown] = useState<string | null>(null) // stays while the dialog fades out
  useEffect(() => {
    usePreview.setState({ ready: true })
    return () => usePreview.setState({ ready: false })
  }, [])
  useEffect(() => {
    if (name) setShown(name)
  }, [name])
  if (!shown) return null
  return <PreviewDialog key={shown} name={shown} open={name !== null} onClose={close} />
}

function PreviewDialog({ name, open, onClose }: { name: string; open: boolean; onClose: () => void }) {
  const client = useQueryClient()
  const [version, setVersion] = useState('')
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)
  // always read again on opening: Sentient may have written the file since
  const preview = useQuery({
    queryKey: qk.filePreview(name, version),
    queryFn: () => api.files.preview(name, version),
    enabled: open,
    staleTime: 0,
    gcTime: 0,
    retry: false
  })
  const versions = useQuery({ queryKey: qk.fileVersions(name), queryFn: () => api.files.versions(name), enabled: open, staleTime: 0 })
  const list = versions.data?.versions ?? []
  const index = list.findIndex((v) => v.id === version)
  const gone = preview.error instanceof ApiError && preview.error.status === 404

  const use = async () => {
    setBusy(true)
    try {
      await api.files.useVersion(name, version)
      setVersion('')
      await client.invalidateQueries({ queryKey: qk.files })
      toast.success(`${fileBase(name)} is back to that version`)
    } catch (err) {
      toast.error("Couldn't go back to that version", { description: err instanceof Error ? err.message : undefined })
    } finally {
      setBusy(false)
    }
  }

  const data = preview.data
  const said = note ?? data?.note
  return (
    <Dialog
      open={open}
      onOpenChange={(o) => !o && onClose()}
      size="xl"
      title={<span className="block truncate">{fileBase(name)}</span>}
      description={data ? `${version ? `${versionLabel(index, list.length)}, saved` : 'Saved'} ${formatDateTime(data.modified_at)} · ${formatBytes(data.bytes)}` : undefined}
      footer={
        <>
          <div className="min-w-0 flex-1 truncate text-xs text-fg-subtle" title={said ?? undefined}>
            {said}
          </div>
          {list.length > 0 && (
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button size="sm" variant="ghost" leftIcon={<IconHistory size={14} />}>
                  {version ? versionLabel(index, list.length) : 'Earlier versions'}
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="max-h-72 overflow-y-auto">
                <DropdownMenuLabel>Kept for {versions.data?.keep_days ?? 7} days</DropdownMenuLabel>
                <DropdownMenuItem icon={version ? <span className="size-4" /> : <IconCheck />} onSelect={() => setVersion('')}>
                  Now
                </DropdownMenuItem>
                {list.map((v, i) => (
                  <DropdownMenuItem
                    key={v.id}
                    icon={v.id === version ? <IconCheck /> : <span className="size-4" />}
                    shortcut={formatDateTime(v.saved_at)}
                    onSelect={() => setVersion(v.id)}
                  >
                    {versionLabel(i, list.length)}
                  </DropdownMenuItem>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
          )}
          {version ? (
            <Button size="sm" variant="primary" loading={busy} disabled={!data} onClick={() => void use()}>
              Use this version
            </Button>
          ) : (
            <Button size="sm" leftIcon={<IconExternalLink size={14} />} disabled={gone} onClick={() => void openInApp(name)}>
              Open
            </Button>
          )}
        </>
      }
    >
      <div className="h-[68vh] overflow-hidden rounded-lg border border-border bg-sunken">
        {preview.isPending ? (
          <div className="flex h-full items-center justify-center"><Spinner /></div>
        ) : preview.isError ? (
          <Message>{gone ? 'This file is no longer there.' : "The preview couldn't be loaded."}</Message>
        ) : (
          <Body key={version} name={name} version={version} data={preview.data} onNote={setNote} />
        )}
      </div>
    </Dialog>
  )
}

function Message({ children }: { children: React.ReactNode }) {
  return <div className="flex h-full items-center justify-center p-8 text-center text-sm text-fg-muted">{children}</div>
}

function Body({ name, version, data, onNote }: { name: string; version: string; data: Preview; onNote: (note: string | null) => void }) {
  useEffect(() => () => onNote(null), [onNote])
  if (data.kind === 'page') {
    // no scripts, no forms and no access to the window; a link opens in the browser
    return <iframe title={fileBase(name)} srcDoc={data.html} sandbox="allow-popups" referrerPolicy="no-referrer" className="size-full border-0 bg-white" />
  }
  if (data.kind === 'text') {
    return <pre className="selectable h-full overflow-auto whitespace-pre-wrap break-words p-4 font-mono text-xs leading-relaxed text-fg-muted">{data.text}</pre>
  }
  if (data.kind === 'image') {
    return (
      <div className="flex h-full items-center justify-center p-4">
        <img src={api.files.contentUrl(name, version, data.modified_at)} alt={fileBase(name)} className="max-h-full max-w-full object-contain" />
      </div>
    )
  }
  if (data.kind === 'pdf') return <PdfBody name={name} version={version} at={data.modified_at} onNote={onNote} />
  return <Message>{data.note ?? 'There is no preview for this kind of file.'}</Message>
}

function PdfBody({ name, version, at, onNote }: { name: string; version: string; at: string; onNote: (note: string | null) => void }) {
  const file = useQuery({
    queryKey: [...qk.filePreview(name, version), 'bytes', at],
    queryFn: async () => (await api.files.download(name, version)).arrayBuffer(),
    structuralSharing: false,
    gcTime: 0,
    retry: false
  })
  const note = useCallback((text: string | null) => onNote(text), [onNote])
  if (file.isError) return <Message>The preview couldn't be loaded.</Message>
  if (!file.data) return <div className="flex h-full items-center justify-center"><Spinner /></div>
  return (
    <div className="h-full overflow-y-auto">
      <Suspense fallback={<div className="flex justify-center p-10"><Spinner /></div>}>
        <PdfPages data={file.data} onNote={note} />
      </Suspense>
    </div>
  )
}
