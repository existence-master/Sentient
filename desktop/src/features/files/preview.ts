import { create } from 'zustand'

interface PreviewState {
  /** The file being looked at, relative to `files/`; null when nothing is open. */
  name: string | null
  /** This window can show previews (the small ask window can't). */
  ready: boolean
  open: (name: string) => void
  close: () => void
}

export const usePreview = create<PreviewState>()((set) => ({
  name: null,
  ready: false,
  open: (name) => set({ name }),
  close: () => set({ name: null })
}))

/** Files with a preview of their own; anything else opens in its app right away. */
export const PREVIEW_RE =
  /\.(docx|xlsx|xlsm|pptx|pdf|html?|md|markdown|csv|tsv|txt|json|ya?ml|xml|log|py|js|ts|sql|toml|ini|srt|vtt|ics|png|jpe?g|gif|webp|bmp)$/i

export function versionLabel(index: number, total: number): string {
  return index < 0 ? 'Now' : `Version ${total - index}`
}
