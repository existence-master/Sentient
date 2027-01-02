/** React Query hooks for §27 lists (#690). Live: `lists.updated`. */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { api, errorMessage } from '@/lib/api'
import type { ListDetail } from '@/lib/types'
import { qk } from './queryKeys'

export function useLists() {
  return useQuery({ queryKey: qk.lists, queryFn: api.lists.all })
}

export function useList(id: string | undefined) {
  return useQuery({ queryKey: qk.list(id ?? ''), queryFn: () => api.lists.get(id!), enabled: !!id })
}

/** One mutation for every change: run it, then read the lists again. A change that fails says so. */
export function useListChange() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (change: () => Promise<unknown>) => change(),
    onError: (e) => toast.error("Couldn't change the list", { description: errorMessage(e) }),
    onSettled: () => qc.invalidateQueries({ queryKey: qk.lists })
  })
}

/** Tick or untick at once on the screen; the engine's answer follows. */
export function useTick(listId: string) {
  const qc = useQueryClient()
  const key = qk.list(listId)
  const show = (id: string, done: boolean) =>
    qc.setQueryData<ListDetail>(key, (l) => l && { ...l, items: l.items.map((i) => (i.id === id ? { ...i, done } : i)) })
  return useMutation({
    mutationFn: ({ id, done }: { id: string; done: boolean }) => api.lists.changeItem(listId, id, { done }),
    onMutate: async ({ id, done }) => {
      await qc.cancelQueries({ queryKey: key })
      show(id, done)
    },
    onError: (e, { id, done }) => {
      show(id, !done)
      toast.error("Couldn't change the list", { description: errorMessage(e) })
    },
    onSettled: () => qc.invalidateQueries({ queryKey: qk.lists })
  })
}
