/** The files in each chat's message box, like the text in `drafts.ts`: they outlive the box, and so does an upload. */
import { create } from 'zustand'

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

export const NONE: PendingAttachment[] = []

export const useAttached = create<{ chats: Record<string, PendingAttachment[]> }>(() => ({ chats: {} }))

export const attachedTo = (key: string) => useAttached.getState().chats[key] ?? NONE

export function setAttached(key: string, change: (list: PendingAttachment[]) => PendingAttachment[]) {
  const next = change(attachedTo(key))
  const { [key]: _old, ...rest } = useAttached.getState().chats
  void _old
  useAttached.setState({ chats: next.length ? { ...rest, [key]: next } : rest })
}

/** The chat is gone (an incognito chat that was left). */
export function dropAttached(key: string) {
  for (const a of attachedTo(key)) {
    a.abort?.abort()
    if (a.previewUrl) URL.revokeObjectURL(a.previewUrl)
  }
  setAttached(key, () => [])
}
