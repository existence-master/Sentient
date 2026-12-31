/** Go back to one of your messages, or carry on from a reply in a new chat (#188). */
import { useCallback } from 'react'
import { useNavigate } from 'react-router'
import { toast } from 'sonner'
import { qk } from '@/hooks/queryKeys'
import { api, errorMessage } from '@/lib/api'
import { queryClient } from '@/lib/queryClient'
import { useChat } from '@/stores/chat'

/** What the message box does: `keep` puts a draft after the text, `replaces` only acts while the box still holds that. */
export interface Inject {
  text: string
  nonce: number
  keep?: boolean
  replaces?: string
}

export function injected(current: string, inject: Inject): string {
  if (inject.replaces !== undefined && current !== inject.replaces) return current
  return inject.keep && current.trim() ? `${inject.text}\n\n${current}` : inject.text
}

export const rewindToast = (sessionId: string) => `rewind-${sessionId}`

/** "Sentient did 2 things after that message..." for the notice after going back; nothing when it did none. */
export function stayedDone(done: number): string | undefined {
  if (!done) return undefined
  return `Sentient did ${done === 1 ? 'one thing' : `${done} things`} after it, like setting a reminder or sending something. That stays done.`
}

export function useBranch(sessionId: string | undefined, opts: { incognito: boolean; inject: (i: Inject) => void; attach: (names: string[]) => void }) {
  const navigate = useNavigate()
  const { incognito, inject, attach } = opts

  const goBack = useCallback(
    async (messageId: string) => {
      if (!sessionId) return
      const reread = () => {
        useChat.getState().dropLive(sessionId)
        return queryClient.invalidateQueries({ queryKey: qk.messages(sessionId) })
      }
      try {
        const res = await api.sessions.rewind(sessionId, messageId)
        await reread()
        inject({ text: res.text, nonce: Date.now(), keep: true })
        attach(res.attachments)
        toast('You went back to this message', {
          id: rewindToast(sessionId),
          description: stayedDone(res.done),
          duration: 12_000,
          position: 'top-center', // the usual corner covers the Send button, which is what comes next
          action: {
            label: 'Undo',
            onClick: () =>
              void api.sessions
                .undoRewind(sessionId, res.rewound_id)
                .then(() => {
                  inject({ text: '', nonce: Date.now(), replaces: res.text })
                  return reread()
                })
                .catch((e) => toast.error("Couldn't put the messages back", { description: errorMessage(e) }))
          }
        })
      } catch (e) {
        toast.error("Couldn't go back", { description: errorMessage(e) })
      }
    },
    [sessionId, inject, attach]
  )

  const continueInNewChat = useCallback(
    async (messageId: string) => {
      if (!sessionId) return
      try {
        const { session_id } = await api.sessions.fork(sessionId, messageId)
        useChat.getState().adopt(session_id, { incognito })
        await queryClient.invalidateQueries({ queryKey: qk.sessions })
        navigate(`/chat/${session_id}`)
        toast.success('This is a new chat', { description: 'It starts with everything said up to there. The first chat stays as it was.' })
      } catch (e) {
        toast.error("Couldn't start a new chat from here", { description: errorMessage(e) })
      }
    },
    [sessionId, incognito, navigate]
  )

  return { goBack, continueInNewChat }
}
