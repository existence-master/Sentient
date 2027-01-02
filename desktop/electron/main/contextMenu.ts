import { app, clipboard, Menu, shell, type BrowserWindow, type MenuItemConstructorOptions, type Session, type WebFrameMain } from 'electron'
import { canOpenExternalUrl, contextMenuItems, isAppDocumentUrl, preferredSpellCheckerLanguages } from './context-menu-logic'

// The main and Ask windows share the default session. Configure its language list once, not on each right-click.
const configuredSessions = new WeakSet<Session>()

function configureSpellchecker(session: Session): void {
  // On macOS the operating system's spell checker detects languages itself.
  if (process.platform === 'darwin' || configuredSessions.has(session)) return
  configuredSessions.add(session)
  const languages = preferredSpellCheckerLanguages(app.getPreferredSystemLanguages(), session.availableSpellCheckerLanguages, session.getSpellCheckerLanguages())
  if (languages.length) session.setSpellCheckerLanguages(languages)
}

export function installContextMenu(win: BrowserWindow, appURL: string): void {
  const contents = win.webContents
  configureSpellchecker(contents.session)

  // Never offer privileged clipboard or edit actions to MCP app cards, other child frames, or other pages.
  const ownsFrame = (frame: WebFrameMain | null): boolean => {
    if (contents.isDestroyed() || !frame || frame.isDestroyed() || frame.detached || frame.parent !== null) return false
    const main = contents.mainFrame
    return frame.processId === main.processId && frame.routingId === main.routingId && isAppDocumentUrl(frame.url, appURL)
  }

  contents.on('context-menu', (_event, params) => {
    const frame = params.frame
    if (!ownsFrame(frame)) return
    // Some Electron versions leave frameURL empty for the top-level document. The actual top frame is checked above.
    const items = contextMenuItems({ ...params, frameURL: params.frameURL || params.pageURL }, appURL)
    if (!items.length) return

    // A native popup can outlive a navigation or focus change. Recheck the frame when the item is chosen.
    const inApp = (action: () => void, needsFocus = false) => () => {
      if (!ownsFrame(frame)) return
      const focused = contents.focusedFrame
      if (needsFocus && focused && !ownsFrame(focused)) return
      action()
    }
    const template = items.map((item): MenuItemConstructorOptions => {
      switch (item.kind) {
        case 'separator':
          return { type: 'separator' }
        case 'edit':
          return { label: item.label, enabled: item.enabled, click: inApp(() => contents[item.command](), true) }
        case 'suggestion':
          return { label: item.label, click: inApp(() => contents.replaceMisspelling(item.word), true) }
        case 'dictionary':
          return { label: item.label, click: inApp(() => { contents.session.addWordToSpellCheckerDictionary(item.word) }, true) }
        case 'copy-link':
          return { label: item.label, click: inApp(() => {
            void clipboard.writeText(item.url).catch(() => console.warn('[shell] context menu could not copy the link'))
          }) }
        case 'open-link':
          return { label: item.label, click: inApp(() => {
            if (canOpenExternalUrl(item.url)) {
              void shell.openExternal(item.url).catch(() => console.warn('[shell] context menu could not open the link'))
            }
          }) }
      }
    })
    Menu.buildFromTemplate(template).popup({ window: win, x: params.x, y: params.y })
  })
}
