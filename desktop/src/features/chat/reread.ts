/** Chats whose messages moved on the engine (a rewind, or its undo, here or in another window, #188). Until such a chat
 *  was read again nothing is sent in it: what is on screen is not what the model sees. */
import { isCancelledError } from '@tanstack/react-query'
import { create } from 'zustand'
import { qk } from '@/hooks/queryKeys'
import { api } from '@/lib/api'
import { queryClient } from '@/lib/queryClient'

export const useMoved = create<{ since: Record<string, number> }>(() => ({ since: {} }))

export const isBehind = (since: number | undefined, readAt: number | undefined) => since !== undefined && (readAt ?? 0) <= since

/** Its messages moved: read it again. Throws when that fails; the chat then stays behind until a read works. */
export async function readAgain(sessionId: string, moved = true): Promise<void> {
  if (moved) useMoved.setState({ since: { ...useMoved.getState().since, [sessionId]: Date.now() } })
  const queryKey = qk.messages(sessionId)
  await queryClient.cancelQueries({ queryKey }) // one that began before the messages moved
  const read = () => queryClient.fetchQuery({ queryKey, queryFn: () => api.sessions.messages(sessionId), staleTime: 0 })
  try {
    await read()
  } catch (e) {
    if (!isCancelledError(e)) throw e
    await read() // the engine's own message about it came meanwhile and began a newer read: that one counts
  }
}

/** Before something is sent from outside the message box: true once the chat is up to date. */
export async function caughtUp(sessionId: string): Promise<boolean> {
  const readAt = queryClient.getQueryState(qk.messages(sessionId))?.dataUpdatedAt
  if (!isBehind(useMoved.getState().since[sessionId], readAt)) return true
  try {
    await readAgain(sessionId, false)
    return true
  } catch {
    return false
  }
}
