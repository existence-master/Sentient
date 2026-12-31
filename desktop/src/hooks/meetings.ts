/** React Query hooks for §25 meeting notes (#160). Live: `meetings.updated`. */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import { qk } from './queryKeys'

export function useMeetings() {
  return useQuery({ queryKey: qk.meetings, queryFn: api.meetings.list })
}

export function useMeeting(id: string | undefined) {
  return useQuery({ queryKey: qk.meeting(id ?? ''), queryFn: () => api.meetings.get(id!), enabled: !!id })
}

function useMeetingMutation<A, R>(fn: (arg: A) => Promise<R>) {
  const qc = useQueryClient()
  return useMutation({ mutationFn: fn, onSettled: () => void qc.invalidateQueries({ queryKey: qk.meetings }) })
}

export const useRenameMeeting = () => useMeetingMutation(({ id, title }: { id: string; title: string }) => api.meetings.rename(id, title))
export const useRemoveMeeting = () => useMeetingMutation((id: string) => api.meetings.remove(id))
export const useWriteNotes = () => useMeetingMutation((id: string) => api.meetings.writeNotes(id))
export const useStopMeeting = () => useMeetingMutation((id: string) => api.meetings.stop(id))
export const useMeetingTask = () =>
  useMeetingMutation(({ id, actionId }: { id: string; actionId: string }) => api.meetings.makeTask(id, actionId))
