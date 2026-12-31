import { useCallback, useRef, useState } from 'react'
import { toast } from 'sonner'
import { api, errorMessage } from '@/lib/api'
import type { AttachmentView } from '@/lib/chatFold'
import { uid } from '@/lib/utils'

export interface PendingAttachment {
  id: string
  file: File
  status: 'uploading' | 'done' | 'error'
  progress: number
  /** Server-side name once uploaded (e.g. `uploads/report.pdf`). */
  name?: string
  size: number
  mime: string
  previewUrl?: string
  error?: string
  abort?: AbortController
  /** `screen`: shared with Share this window / Share a region; kept in files/screens and marks the chat (ADR 0018). */
  source?: 'screen'
}

const MAX_BYTES = 50 * 1024 * 1024

/** Upload files to `POST /api/files` with progress; returns chips state + helpers. */
export function useAttachments() {
  const [items, setItems] = useState<PendingAttachment[]>([])
  const itemsRef = useRef(items)
  itemsRef.current = items
  // screen captures removed while uploading: the upload finishes and the file is deleted by its server name
  const removedScreens = useRef(new Set<string>())

  const update = (id: string, patch: Partial<PendingAttachment>) =>
    setItems((list) => list.map((x) => (x.id === id ? { ...x, ...patch } : x)))

  const start = useCallback((item: PendingAttachment) => {
    const abort = new AbortController()
    update(item.id, { status: 'uploading', progress: 0, error: undefined, abort })
    api.files
      .upload(item.file, item.file.name || `pasted-${Date.now()}.png`, {
        signal: abort.signal,
        extra: item.source ? { source: item.source } : undefined,
        onProgress: (p) => update(item.id, { progress: p })
      })
      .then((res) => {
        if (removedScreens.current.delete(item.id)) {
          void api.files.delete(res.name).catch(() => undefined)
          return
        }
        update(item.id, { status: 'done', progress: 1, name: res.name, size: res.size, mime: res.mime })
      })
      .catch((err) => {
        if (removedScreens.current.delete(item.id) || (err as Error)?.name === 'AbortError') return
        update(item.id, { status: 'error', error: errorMessage(err) })
      })
  }, [])

  const add = useCallback(
    (files: FileList | File[], opts?: { source?: 'screen' }) => {
      const next: PendingAttachment[] = []
      for (const file of Array.from(files)) {
        if (file.size > MAX_BYTES) {
          toast.error(`${file.name} is too large`, { description: 'Attachments can be up to 50 MB.' })
          continue
        }
        next.push({
          id: uid(),
          file,
          status: 'uploading',
          progress: 0,
          size: file.size,
          mime: file.type,
          source: opts?.source,
          previewUrl: file.type.startsWith('image/') ? URL.createObjectURL(file) : undefined
        })
      }
      if (!next.length) return
      setItems((list) => [...list, ...next])
      next.forEach(start)
    },
    [start]
  )

  const remove = useCallback((id: string) => {
    const item = itemsRef.current.find((x) => x.id === id)
    if (item?.previewUrl) URL.revokeObjectURL(item.previewUrl)
    // a screen capture the user took back is deleted, not left behind in the files folder
    if (item?.source === 'screen') {
      if (item.name) void api.files.delete(item.name).catch(() => undefined)
      else if (item.status === 'uploading') removedScreens.current.add(id)
    } else item?.abort?.abort()
    setItems((list) => list.filter((x) => x.id !== id))
  }, [])

  const retry = useCallback((id: string) => {
    const item = itemsRef.current.find((x) => x.id === id)
    if (item) start(item)
  }, [start])

  /** Hand the uploaded files over to a message (preview URLs now belong to the message). */
  const take = useCallback((): AttachmentView[] => {
    const done = itemsRef.current.filter((x) => x.status === 'done' && x.name)
    setItems([])
    return done.map((x) => ({ name: x.name as string, size: x.size, mime: x.mime, previewUrl: x.previewUrl }))
  }, [])

  /** Files a message already had, back in the message box (the user went back to that message, #188). Returns the names
   *  that weren't there yet. */
  const attach = useCallback((names: string[]): string[] => {
    const back = names.map((name): PendingAttachment => {
      const base = name.split('/').pop() ?? name
      const image = /\.(png|jpe?g|gif|webp|bmp)$/i.test(base)
      return { id: uid(), file: new File([], base), status: 'done', progress: 1, name, size: 0, mime: '', previewUrl: image ? api.files.contentUrl(name) : undefined }
    })
    const fresh = back.filter((b) => !itemsRef.current.some((x) => x.name === b.name))
    if (fresh.length) setItems((list) => [...list, ...fresh])
    return fresh.map((b) => b.name as string)
  }, [])

  /** ... and out again when they undo that. The files themselves still belong to the message. */
  const detach = useCallback((names: string[]) => setItems((list) => list.filter((x) => !x.name || !names.includes(x.name))), [])

  return {
    items,
    add,
    attach,
    detach,
    remove,
    retry,
    take,
    uploading: items.some((x) => x.status === 'uploading'),
    ready: items.filter((x) => x.status === 'done').length
  }
}
