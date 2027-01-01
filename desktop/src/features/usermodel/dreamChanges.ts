/** Words for what a night changed in your memories, and for undoing it (#181). */
import type { DreamChange, DreamUndone } from '@/lib/types'

/** What a change did, in a line under the memory that stayed (#181). */
export function dreamChangeNote(c: DreamChange): string {
  const others = c.others.map((o) => `“${o}”`).join(', ')
  if (c.kind === 'merged') return `Merged from ${others}`
  if (c.kind === 'language') return `Also saved in another language: ${others}`
  if (c.kind === 'contradiction') return `Replaced ${others}`
  return 'It kept coming up, so I’m keeping it for the long term'
}

export const DREAM_KEPT_REASON: Record<'changed' | 'expired', string> = {
  changed: 'Changed since then',
  expired: 'Would have faded by now'
}

/** What to say after an undo: a title, and why some changes stayed. */
export function dreamUndoMessage(r: Pick<DreamUndone, 'undone' | 'skipped'>): { title: string; description?: string } {
  const left = r.skipped.length
  if (!r.undone) return { title: 'Nothing was undone', description: left ? 'These memories changed or faded since that night.' : undefined }
  return {
    title: r.undone === 1 ? 'Undid 1 change' : `Undid ${r.undone} changes`,
    description: left ? `${left === 1 ? '1 stayed' : `${left} stayed`}, because the memory changed or faded since that night.` : undefined
  }
}
