/** Lists (#690): shopping, packing, books to read. What Sentient puts on them when you ask shows here at once. */
import { IconAlertTriangle, IconCheck, IconChecklist, IconPencil, IconPlus, IconTrash, IconX } from '@tabler/icons-react'
import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { useNavigate, useParams } from 'react-router'
import { toast } from 'sonner'
import { Button, Dialog, EmptyState, Field, IconButton, Input, PageHeader, ScrollArea, Skeleton } from '@/components/ui'
import { useList, useListChange, useLists, useTick } from '@/hooks/lists'
import { qk } from '@/hooks/queryKeys'
import { ApiError, api, errorMessage } from '@/lib/api'
import type { ListDetail, ListItem, UserList } from '@/lib/types'
import { cn } from '@/lib/utils'

export function ListsPage() {
  const { listId } = useParams()
  const { data, isLoading, isError, error, refetch } = useLists()
  const [making, setMaking] = useState(false)
  const navigate = useNavigate()
  const latest = data?.lists[0]?.id
  const shown = listId ?? latest
  const lists = [...(data?.lists ?? [])].sort((a, b) => a.name.localeCompare(b.name))
  // stay on the list that was open first, also when another one changes
  useEffect(() => {
    if (!listId && latest) navigate(`/lists/${latest}`, { replace: true })
  }, [listId, latest, navigate])

  return (
    <div className="flex h-full flex-col">
      <PageHeader
        icon={<IconChecklist />}
        title="Lists"
        description={'Say "add eggs to my shopping list" in any chat, or write on a list here.'}
        actions={
          <Button variant="primary" disabled={!data} onClick={() => setMaking(true)}>
            <IconPlus size={16} /> New list
          </Button>
        }
      />
      {isLoading ? (
        <div className="space-y-2 px-8">
          <Skeleton className="h-10" />
          <Skeleton className="h-10" />
        </div>
      ) : isError ? (
        <EmptyState
          icon={<IconAlertTriangle />}
          title="Couldn't load your lists"
          description={errorMessage(error)}
          action={<Button onClick={() => void refetch()}>Try again</Button>}
        />
      ) : !shown ? (
        <EmptyState
          icon={<IconChecklist />}
          title="No lists yet"
          description={'Tell Sentient "add eggs and milk to my shopping list" and the list is made for you.'}
        />
      ) : (
        <div className="flex min-h-0 flex-1 border-t border-border">
          <ScrollArea className="w-60 shrink-0 border-r border-border">
            <Names lists={lists} selected={shown} />
          </ScrollArea>
          <ScrollArea className="min-w-0 flex-1">
            <ListView key={shown} id={shown} />
          </ScrollArea>
        </div>
      )}
      <NameDialog open={making} onOpenChange={setMaking} />
    </div>
  )
}

function Names({ lists, selected }: { lists: UserList[]; selected: string }) {
  const navigate = useNavigate()
  return (
    <ul className="space-y-0.5 p-2">
      {lists.map((l) => (
        <li key={l.id}>
          <button
            type="button"
            onClick={() => navigate(`/lists/${l.id}`)}
            aria-current={l.id === selected}
            className={cn(
              'flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-sm transition-colors',
              l.id === selected ? 'bg-elevated text-fg' : 'text-fg-muted hover:bg-elevated/60'
            )}
          >
            <span className="min-w-0 flex-1 truncate font-medium">{l.name}</span>
            {l.open > 0 && <span className="text-xs tabular-nums text-fg-subtle">{l.open}</span>}
          </button>
        </li>
      ))}
    </ul>
  )
}

/** Name a new list, or rename `list`. */
function NameDialog({ open, onOpenChange, list }: { open: boolean; onOpenChange: (o: boolean) => void; list?: ListDetail }) {
  const navigate = useNavigate()
  const change = useListChange()
  const [name, setName] = useState(list?.name ?? '')
  const save = () => {
    if (!name.trim() || change.isPending) return
    change.mutate(
      async () => {
        const saved = list ? await api.lists.rename(list.id, name) : await api.lists.create(name)
        onOpenChange(false)
        if (!list) {
          setName('')
          navigate(`/lists/${saved.id}`)
        }
      }
    )
  }
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title={list ? 'Rename list' : 'New list'}
      footer={
        <>
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button variant="primary" disabled={!name.trim()} loading={change.isPending} onClick={save}>
            {list ? 'Rename' : 'Make the list'}
          </Button>
        </>
      }
    >
      <Field label="Name" htmlFor="list-name">
        <Input
          id="list-name"
          value={name}
          maxLength={60}
          placeholder="Packing for Goa"
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && save()}
        />
      </Field>
    </Dialog>
  )
}

function ListView({ id }: { id: string }) {
  const { data: list, isLoading, error, refetch } = useList(id)
  const change = useListChange()
  const qc = useQueryClient()
  const navigate = useNavigate()
  const [renaming, setRenaming] = useState(false)
  const [text, setText] = useState('')

  if (isLoading)
    return (
      <div className="space-y-3 p-8">
        <Skeleton className="h-8 w-48" />
        <Skeleton className="h-24" />
      </div>
    )
  // also when it was deleted somewhere else: the last answer is still there then
  if (error instanceof ApiError && error.status === 404)
    return <EmptyState icon={<IconChecklist />} title="This list is gone" description="It was deleted." />
  if (!list)
    return (
      <EmptyState
        icon={<IconAlertTriangle />}
        title="Couldn't load this list"
        description={errorMessage(error)}
        action={<Button onClick={() => void refetch()}>Try again</Button>}
      />
    )

  const left = list.items.filter((i) => !i.done)
  const done = list.items.filter((i) => i.done)
  const undo = (what: string, back: () => Promise<unknown>) =>
    toast(what, { action: { label: 'Undo', onClick: () => change.mutate(back) } })

  const add = () => {
    const wanted = text.trim()
    if (!wanted || change.isPending) return
    change.mutate(async () => {
      const { already } = await api.lists.addItems(id, [wanted])
      if (already.length) toast(`${already[0]} is already on this list`)
      setText((now) => (now.trim() === wanted ? '' : now)) // not what was typed meanwhile
    })
  }
  const remove = () =>
    change.mutate(async () => {
      await api.lists.remove(id)
      // gone from the names first, or /lists would open it again
      qc.setQueryData<{ lists: UserList[] }>(qk.lists, (d) => d && { ...d, lists: d.lists.filter((l) => l.id !== id) })
      navigate('/lists')
      undo(`${list.name} is deleted`, async () => {
        await api.lists.restore(id)
        navigate(`/lists/${id}`)
      })
    })
  const removeItem = (item: ListItem) =>
    change.mutate(async () => {
      await api.lists.removeItem(id, item.id)
      undo(`${item.text} is deleted`, () => api.lists.restoreItems(id, [item.id]))
    })
  const clearDone = () =>
    change.mutate(async () => {
      const { deleted } = await api.lists.clearDone(id)
      undo(deleted.length === 1 ? '1 ticked thing is deleted' : `${deleted.length} ticked things are deleted`, () => api.lists.restoreItems(id, deleted))
    })

  const row = (i: ListItem) => <Item key={i.id} listId={id} item={i} onRemove={() => removeItem(i)} />

  return (
    <article className="mx-auto max-w-2xl space-y-4 px-8 py-6">
      <header className="flex items-center gap-1">
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-lg font-semibold text-fg">{list.name}</h2>
          {list.source && <p className="text-xs text-fg-subtle">Made in a chat that had read {list.source}</p>}
        </div>
        <IconButton label="Rename" icon={<IconPencil size={16} />} onClick={() => setRenaming(true)} />
        <IconButton label="Delete list" icon={<IconTrash size={16} />} onClick={remove} />
      </header>

      <Input
        value={text}
        maxLength={200}
        aria-label="Add to this list"
        placeholder="Add something"
        leftIcon={<IconPlus size={16} />}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => e.key === 'Enter' && add()}
      />

      {left.length === 0 && (
        <p className="py-4 text-center text-sm text-fg-subtle">{done.length ? 'Everything here is ticked off.' : 'Nothing on this list yet.'}</p>
      )}

      {/* one array for both parts, so a ticked item moves down and keeps the keyboard focus */}
      <ul>
        {[
          ...left.map(row),
          done.length > 0 && (
            <li key="ticked" className="mt-4 flex items-center justify-between border-t border-border pt-3">
              <h3 className="text-xs font-medium text-fg-subtle">Ticked off ({done.length})</h3>
              <Button size="sm" variant="ghost" onClick={clearDone}>
                Delete these
              </Button>
            </li>
          ),
          ...done.map(row)
        ]}
      </ul>
      {renaming && <NameDialog open onOpenChange={setRenaming} list={list} />}
    </article>
  )
}

function Item({ listId, item, onRemove }: { listId: string; item: ListItem; onRemove: () => void }) {
  const tick = useTick(listId)
  const change = useListChange()
  const [text, setText] = useState<string | null>(null) // while it is being changed
  const save = () => {
    const wanted = (text ?? '').trim()
    setText(null)
    if (wanted && wanted !== item.text) change.mutate(() => api.lists.changeItem(listId, item.id, { text: wanted }))
  }
  return (
    <li className="group flex min-h-10 items-center gap-3 rounded-lg px-2 hover:bg-elevated/60">
      <button
        type="button"
        role="checkbox"
        aria-checked={item.done}
        aria-label={item.text}
        // one at a time, so a tick that fails goes back to what the engine has
        onClick={() => !tick.isPending && tick.mutate({ id: item.id, done: !item.done })}
        className={cn(
          'flex size-5 shrink-0 items-center justify-center rounded-md border outline-none transition-colors focus-visible:ring-2 focus-visible:ring-accent/40',
          item.done ? 'border-accent bg-accent text-accent-fg' : 'border-border-strong hover:border-accent'
        )}
      >
        {item.done && <IconCheck size={14} stroke={3} />}
      </button>
      {text === null ? (
        <span className="min-w-0 flex-1 py-2">
          <button
            type="button"
            title="Change"
            onClick={() => setText(item.text)}
            className={cn('block max-w-full break-words text-left text-sm', item.done ? 'text-fg-subtle line-through' : 'text-fg')}
          >
            {item.text}
          </button>
          {item.source && <span className="block text-xs text-fg-subtle">Added in a chat that had read {item.source}</span>}
        </span>
      ) : (
        <Input
          autoFocus
          size="sm"
          value={text}
          maxLength={200}
          aria-label="Change"
          wrapperClassName="flex-1"
          onChange={(e) => setText(e.target.value)}
          onBlur={save}
          onKeyDown={(e) => {
            if (e.key === 'Enter') save()
            if (e.key === 'Escape') setText(null)
          }}
        />
      )}
      <IconButton
        label={`Delete ${item.text}`}
        icon={<IconX size={15} />}
        size="sm"
        className="opacity-0 focus-visible:opacity-100 group-hover:opacity-100"
        onClick={onRemove}
      />
    </li>
  )
}
