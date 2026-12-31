/** Go back to one of your messages, or carry on from a reply in a new chat (#188). */
import { useCallback, useRef, useState } from 'react'
import { useNavigate } from 'react-router'
import { toast } from 'sonner'
import { qk } from '@/hooks/queryKeys'
import { api, errorMessage, isApiError } from '@/lib/api'
import { queryClient } from '@/lib/queryClient'
import type { TranscriptMessage } from '@/lib/types'
import { useChat, type LiveSession } from '@/stores/chat'
import { draftOf, putDraft } from './drafts'
import { readAgain } from './reread'
import { useRewound } from './rewound'

/** The message comes back above what was already typed. */
export const withDraft = (text: string, draft: string) => (draft.trim() ? `${text}\n\n${draft}` : text)

/** What Sentient did in the turns that went, in one sentence; nothing when it did none. */
export function stayedDone(done: number): string | undefined {
  if (!done) return undefined
  return `Sentient did ${done === 1 ? 'one thing' : `${done} things`} after it, like setting a reminder or sending something. That stays done.`
}

/** What the engine calls a message of this chat, or undefined when it has none. A reply that is still shown as it came in
 *  (with a notice under it) has an id of the window's own, and so does the message it answers. */
export function savedId(itemId: string, rows: TranscriptMessage[], live: LiveSession | undefined): string | undefined {
  const at = (id: string | null | undefined) => (id ? rows.findIndex((r) => r.id === id) : -1)
  if (at(itemId) >= 0) return itemId
  const reply = at(live?.turn.messageId)
  if (!live || reply < 0) return undefined
  if (itemId === live.turn.id) return rows[reply].id
  if (itemId !== live.user.id) return undefined
  return rows.slice(0, reply).findLast((r) => r.role === 'user' && !r.interjection)?.id
}

/** Read the chat after its messages moved. The box stays closed until that worked (`isBehind`). */
async function show(sessionId: string): Promise<void> {
  try {
    await readAgain(sessionId)
  } catch (e) {
    toast.error("The messages moved, but the chat couldn't be read again", {
      id: `reread-${sessionId}`,
      description: `${errorMessage(e)} You can write here again after that works.`,
      duration: Infinity,
      action: { label: 'Try again', onClick: () => void show(sessionId) }
    })
  }
}

interface Opts {
  incognito: boolean
  attach: (names: string[]) => string[]
  detach: (names: string[]) => void
}

export function useBranch(sessionId: string | undefined, { incognito, attach, detach }: Opts) {
  const navigate = useNavigate()
  const [busy, setBusy] = useState(false) // the engine moves the messages
  const running = useRef(false) // one at a time, also for a double click
  const alone = useCallback(async (work: () => Promise<void>) => {
    if (running.current) return
    running.current = true
    setBusy(true)
    try {
      await work()
    } finally {
      running.current = false
      setBusy(false)
    }
  }, [])

  const move = useCallback(
    async (failed: string, change: (id: string) => Promise<void>) => {
      if (!sessionId) return
      await alone(async () => {
        try {
          await change(sessionId)
        } catch (e) {
          toast.error(failed, { description: errorMessage(e) })
          return
        }
        useChat.getState().dropLive(sessionId)
        await show(sessionId)
      })
      window.dispatchEvent(new Event('sentient:focus-composer'))
    },
    [sessionId, alone]
  )

  const goBack = useCallback(
    (messageId: string) =>
      move("Couldn't go back", async (id) => {
        const res = await api.sessions.rewind(id, messageId)
        const before = draftOf(id)
        const after = res.text ? withDraft(res.text, before) : before
        putDraft(id, after)
        useRewound.getState().add(id, { rewoundId: res.rewound_id, done: res.done, before, after, attached: attach(res.attachments) })
      }),
    [move, attach]
  )

  const undo = useCallback(
    () =>
      move("Couldn't put the messages back", async (id) => {
        const last = useRewound.getState().chats[id]?.at(-1)
        if (!last) return
        try {
          await api.sessions.undoRewind(id, last.rewoundId)
        } catch (e) {
          // the chat went on somewhere else, or those messages are gone: there is nothing left to undo
          if (isApiError(e) && (e.status === 404 || /went on/.test(errorMessage(e)))) useRewound.getState().forget(id)
          throw e
        }
        useRewound.getState().undone(id, last.rewoundId)
        if (draftOf(id) === last.after) putDraft(id, last.before)
        detach(last.attached)
      }),
    [move, detach]
  )

  const continueInNewChat = useCallback(
    (messageId: string) => alone(async () => {
      if (!sessionId) return
      try {
        const { session_id } = await api.sessions.fork(sessionId, messageId)
        useChat.getState().adopt(session_id, { incognito, opening: true })
        await queryClient.invalidateQueries({ queryKey: qk.sessions })
        navigate(`/chat/${session_id}`)
        toast.success('This is a new chat', {
          description: incognito
            ? 'It starts with everything said up to there, and it is incognito too. The first chat is deleted, like every incognito chat you leave.'
            : 'It starts with everything said up to there. The first chat stays as it was.'
        })
      } catch (e) {
        toast.error("Couldn't start a new chat from here", { description: errorMessage(e) })
      }
    }),
    [sessionId, incognito, navigate, alone]
  )

  return { goBack, undo, continueInNewChat, busy }
}
