/** What is typed but not sent, per chat. It outlives the message box, which exists only while its chat is open. */
const drafts = new Map<string, string>()
const boxes = new Map<string, (text: string) => void>()

export const draftOf = (key: string) => drafts.get(key) ?? ''

export function keepDraft(key: string, text: string) {
  if (text) drafts.set(key, text)
  else drafts.delete(key)
}

/** Change a chat's draft from outside its message box, whether the box is open or not. */
export function putDraft(key: string, text: string) {
  keepDraft(key, text)
  boxes.get(key)?.(text)
}

/** The open message box of a chat. Returns how to let go of it. */
export function registerBox(key: string, set: (text: string) => void) {
  boxes.set(key, set)
  return () => {
    if (boxes.get(key) === set) boxes.delete(key)
  }
}
