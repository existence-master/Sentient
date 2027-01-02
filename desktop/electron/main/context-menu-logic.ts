import { fileURLToPath } from 'node:url'

/** The context menu's decisions are plain data, so they can be checked without Electron. */
type EditCommand = 'undo' | 'redo' | 'cut' | 'copy' | 'paste' | 'pasteAndMatchStyle' | 'selectAll'

export interface ContextMenuInput {
  frameURL: string
  isEditable: boolean
  selectionText: string
  linkURL: string
  misspelledWord: string
  dictionarySuggestions: string[]
  /** Electron may report false even while returning a misspelled word and real suggestions. */
  spellcheckEnabled: boolean
  formControlType: string
  editFlags: {
    canUndo: boolean
    canRedo: boolean
    canCut: boolean
    canCopy: boolean
    canPaste: boolean
    canSelectAll: boolean
  }
}

export type ContextMenuItem =
  | { kind: 'separator' }
  | { kind: 'edit'; command: EditCommand; label: string; enabled: boolean }
  | { kind: 'suggestion'; label: string; word: string }
  | { kind: 'dictionary'; label: string; word: string }
  | { kind: 'copy-link' | 'open-link'; label: string; url: string }

/** The same external-link policy as the window and the preload's openExternal bridge. */
export function canOpenExternalUrl(url: string): boolean {
  return /^(https?:|mailto:)/i.test(url)
}

/** A packaged file or the exact development page, not any file URL or localhost prefix. Hash routing is internal. */
export function isAppDocumentUrl(frameURL: string, appURL: string): boolean {
  try {
    const frame = new URL(frameURL)
    const expected = new URL(appURL)
    frame.hash = ''
    expected.hash = ''
    if (frame.protocol === 'file:' && expected.protocol === 'file:') {
      // loadFile and pathToFileURL can spell the same packaged path differently (e.g. [ and %5B).
      // Match the host exactly, reject queries/encoded path separators and compare decoded paths without resolving them.
      if (frame.host !== expected.host || frame.href.includes('?') || expected.href.includes('?')) return false
      if (/%(?:2f|5c|00)/i.test(frame.pathname) || /%(?:2f|5c|00)/i.test(expected.pathname)) return false
      // Decode local URL paths consistently on every platform; nonempty hosts represent Windows UNC paths.
      const options = { windows: expected.hostname !== '' }
      return fileURLToPath(frame, options) === fileURLToPath(expected, options)
    }
    return frame.href === expected.href
  } catch {
    return false
  }
}

export function contextMenuItems(params: ContextMenuInput, appURL: string): ContextMenuItem[] {
  if (!isAppDocumentUrl(params.frameURL, appURL)) return []
  const items: ContextMenuItem[] = []
  const nextGroup = () => {
    if (items.length) items.push({ kind: 'separator' })
  }
  const edit = (command: EditCommand, label: string, enabled: boolean) => items.push({ kind: 'edit', command, label, enabled })
  const flags = params.editFlags

  if (params.isEditable) {
    // Chromium reports the misspelled word under the cursor. Use it even if spellcheckEnabled is false.
    if (params.misspelledWord && params.formControlType !== 'input-password') {
      for (const word of params.dictionarySuggestions.slice(0, 5)) items.push({ kind: 'suggestion', label: word, word })
      items.push({ kind: 'dictionary', label: 'Add to dictionary', word: params.misspelledWord })
      nextGroup()
    }
    edit('undo', 'Undo', flags.canUndo)
    edit('redo', 'Redo', flags.canRedo)
    edit('cut', 'Cut', flags.canCut)
    edit('copy', 'Copy', flags.canCopy)
    edit('paste', 'Paste', flags.canPaste)
    edit('pasteAndMatchStyle', 'Paste as plain text', flags.canPaste)
    edit('selectAll', 'Select all', flags.canSelectAll)
  } else if (params.selectionText) {
    edit('copy', 'Copy', flags.canCopy)
  }

  // The sidebar's entries and other ways around the app are links too, to a file on this computer: not one to copy.
  if (params.linkURL && !isAppDocumentUrl(params.linkURL, appURL)) {
    nextGroup()
    items.push({ kind: 'copy-link', label: 'Copy link', url: params.linkURL })
    if (canOpenExternalUrl(params.linkURL)) items.push({ kind: 'open-link', label: 'Open link', url: params.linkURL })
  }
  return items
}

/** Match preferred system languages to Electron's dictionaries (e.g. fr-FR to fr), keeping their order.
 * Unsupported languages don't replace the session's default when there is no match. */
export function preferredSpellCheckerLanguages(preferred: string[], available: string[], current: string[]): string[] {
  const supported = new Map(available.map((code) => [code.toLowerCase(), code]))
  const selected = new Set<string>()
  for (const language of preferred) {
    const code = language.toLowerCase()
    const base = code.split('-')[0]
    const match = supported.get(code) ?? supported.get(base) ??
      current.map((value) => supported.get(value.toLowerCase())).find((value) => value?.toLowerCase().split('-')[0] === base)
    if (match) {
      // Electron can report both a user's regional preference and its generic alias, e.g. en-US and en.
      // Don't load a second generic dictionary when that language already has a regional match.
      const generic = supported.get(base)
      if (match === generic && [...selected].some((value) => value.toLowerCase().split('-')[0] === base)) continue
      if (generic && match !== generic) selected.delete(generic)
      selected.add(match)
    }
  }
  return [...selected]
}
