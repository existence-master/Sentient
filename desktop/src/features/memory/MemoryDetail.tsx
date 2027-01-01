import { IconBolt, IconCalendar, IconCheck, IconClock, IconGauge, IconHistory, IconHourglassHigh, IconMoodConfuzed, IconPencil, IconReplace, IconRoute, IconTrash, IconX } from '@tabler/icons-react'
import { useEffect, useState } from 'react'
import { Alert, Button, ConfirmDialog, Input, Select, Sheet, Textarea } from '@/components/ui'
import { useMemoryScopes } from '@/hooks/memory'
import { useHotkey } from '@/hooks/useHotkey'
import { formatDateTime } from '@/lib/utils'
import { isOver, toLocalInput } from './actUntil'
import { ExpiryBadge, ScopeIcon, scopeLabel, TopicPill } from './bits'
import { useNow, useOptimisticMemoryActions } from './hooks'
import { countdown, expiresInMs, recentRelative, sourceMeta, type MemoryWithHistory } from './meta'
import { Confidence, SourceLinks } from './SourceLinks'

export function MemoryDetail({
  memory,
  open,
  onOpenChange,
  onForgetSource
}: {
  memory: MemoryWithHistory | null
  open: boolean
  onOpenChange: (open: boolean) => void
  onForgetSource: (source: string) => void
}) {
  const { update, remove, move, setState, setActUntil } = useOptimisticMemoryActions()
  const scopes = useMemoryScopes()
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState('')
  const [confirm, setConfirm] = useState(false)
  const now = useNow()

  useEffect(() => {
    setEditing(false)
    setDraft(memory?.content ?? '')
  }, [memory?.id, memory?.content])

  const dirty = !!memory && draft.trim() !== memory.content && draft.trim().length > 0
  const save = () => {
    if (!memory || !dirty) return
    update.mutate({ id: memory.id, content: draft.trim() })
    setEditing(false)
  }
  useHotkey('mod+enter', save, { enabled: editing && dirty })

  const ms = memory ? expiresInMs(memory, now) : null
  const src = memory ? sourceMeta(memory.source) : null

  return (
    <Sheet
      open={open && !!memory}
      onOpenChange={onOpenChange}
      width={440}
      title="Memory"
      description={memory ? `#${memory.id} · ${memory.memory_type}` : undefined}
      actions={
        memory &&
        !editing && (
          <>
            <Button size="sm" variant="ghost" leftIcon={<IconPencil size={14} />} onClick={() => setEditing(true)}>
              Edit
            </Button>
            <Button size="sm" variant="ghost" className="text-danger hover:text-danger" leftIcon={<IconTrash size={14} />} onClick={() => setConfirm(true)}>
              Forget
            </Button>
          </>
        )
      }
    >
      {memory && src && (
        <div className="space-y-6 p-5">
          {editing ? (
            <div className="space-y-2">
              <Textarea autoFocus autoGrow minHeight={110} value={draft} onChange={(e) => setDraft(e.target.value)} className="text-md" />
              <p className="text-xs text-fg-subtle">Sentient works out the topics and times again when you save. Ctrl+Enter to save.</p>
              <div className="flex justify-end gap-2">
                <Button size="sm" variant="ghost" leftIcon={<IconX size={14} />} onClick={() => (setEditing(false), setDraft(memory.content))}>
                  Cancel
                </Button>
                <Button size="sm" variant="primary" leftIcon={<IconCheck size={14} />} disabled={!dirty} onClick={save}>
                  Save
                </Button>
              </div>
            </div>
          ) : (
            <button type="button" onClick={() => setEditing(true)} className="selectable -m-2 block w-[calc(100%+16px)] rounded-lg p-2 text-left text-lg leading-relaxed text-fg transition-colors hover:bg-hover" title="Click to edit">
              {memory.content}
            </button>
          )}

          <div className="flex flex-wrap gap-1.5 pt-2">
            {memory.topics.map((t) => (
              <TopicPill key={t} topic={t} />
            ))}
            <ExpiryBadge memory={memory} now={now} />
          </div>

          {memory.state === 'disputed' && (
            <Alert tone="warning" icon={<IconMoodConfuzed />} title="You said this isn't right">
              Sentient keeps it here but leaves it out of chats and tasks. Edit it, forget it, or{' '}
              <button type="button" className="font-medium underline underline-offset-2" onClick={() => setState.mutate({ id: memory.id, state: 'current' })}>
                say it's right after all
              </button>
              .
            </Alert>
          )}
          {memory.state === 'superseded' && (
            <Alert tone="info" icon={<IconReplace />} title="Replaced by a newer memory">
              {memory.superseded_by_content ? `Now: "${memory.superseded_by_content}". ` : ''}Sentient keeps this one as history and doesn't use it.{' '}
              <button type="button" className="font-medium underline underline-offset-2" onClick={() => setState.mutate({ id: memory.id, state: 'current' })}>
                It's still true
              </button>
            </Alert>
          )}

          {memory.previous_content && memory.previous_content !== memory.content && (
            <div className="rounded-xl border border-border bg-sunken/60 p-3.5">
              <div className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-fg-muted">
                <IconHistory size={13} /> Previously
              </div>
              <p className="text-sm text-fg-subtle line-through decoration-fg-faint">{memory.previous_content}</p>
            </div>
          )}

          <section aria-label="Where it came from" className="space-y-2">
            <h3 className="flex items-center gap-1.5 text-xs font-medium text-fg-muted">
              <IconRoute size={13} /> Where it came from
            </h3>
            <SourceLinks memory={memory} onForgetSource={onForgetSource} />
          </section>

          <dl className="divide-y divide-border rounded-xl border border-border bg-surface text-sm">
            <Row icon={<IconGauge size={14} />} label="How sure">
              <Confidence memory={memory} />
              {memory.state !== 'disputed' && memory.state !== 'superseded' && (
                <button
                  type="button"
                  onClick={() => setState.mutate({ id: memory.id, state: 'disputed' })}
                  className="mt-1.5 text-xs text-fg-subtle underline-offset-2 hover:text-warning hover:underline"
                >
                  This isn't right
                </button>
              )}
            </Row>
            <Row icon={<ScopeIcon scope={memory.scope} size={14} />} label="Used in">
              <Select
                size="sm"
                className="w-full"
                aria-label="Move to"
                value={memory.scope ?? 'personal'}
                onValueChange={(v) => v !== (memory.scope ?? 'personal') && move.mutate({ id: memory.id, scope: v })}
                options={scopeOptions(scopes.data?.map((s) => s.name) ?? [], memory.scope ?? 'personal')}
              />
              <div className="mt-1 text-xs text-fg-subtle">
                {memory.scope === 'always' ? 'Every chat can use it.' : `Only ${scopeLabel(memory.scope)} chats use it, plus anything you ask about directly.`}
              </div>
            </Row>
            <Row icon={<IconCalendar size={14} />} label="Learned">
              {formatDateTime(memory.created_at)} {recentRelative(memory.created_at) && <span className="text-fg-subtle">· {recentRelative(memory.created_at)}</span>}
            </Row>
            {memory.updated_at > memory.created_at && (
              <Row icon={<IconClock size={14} />} label="Updated">
                {formatDateTime(memory.updated_at)} {recentRelative(memory.updated_at) && <span className="text-fg-subtle">· {recentRelative(memory.updated_at)}</span>}
              </Row>
            )}
            <Row icon={<IconHourglassHigh size={14} />} label="Kept">
              {memory.memory_type === 'short-term' && ms !== null ? (
                <>
                  Until {formatDateTime(memory.expires_at)} <span className="text-fg-subtle">· {countdown(ms)} left</span>
                </>
              ) : (
                <>Long-term, until you edit or forget it</>
              )}
            </Row>
            <Row icon={<IconBolt size={14} />} label="Act on it">
              <ActUntil key={memory.id} memory={memory} now={now} onChange={(until) => setActUntil.mutate({ id: memory.id, until })} />
            </Row>
          </dl>

          {memory.memory_type === 'short-term' && (
            <Alert tone="info" icon={<IconHourglassHigh />}>
              Short-term memories cover plans and temporary situations. Sentient forgets them automatically when they expire.
            </Alert>
          )}
        </div>
      )}
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Forget this memory?"
        description="Sentient will no longer recall it in conversations or tasks. This can't be undone."
        confirmLabel="Forget"
        onConfirm={() => {
          if (!memory) return
          remove.mutate(memory.id)
          onOpenChange(false)
        }}
      />
    </Sheet>
  )
}

/** Until when suggestions and tasks may act on a memory (#651). Chats can always recall it. */
function ActUntil({ memory, now, onChange }: { memory: MemoryWithHistory; now: number; onChange: (until: string | null) => void }) {
  const [draft, setDraft] = useState<string | null>(null)
  const link = 'text-xs text-fg-subtle underline-offset-2 hover:text-fg hover:underline'
  if (draft !== null) {
    const when = new Date(draft)
    const valid = !Number.isNaN(when.getTime())
    return (
      <div className="space-y-2">
        <Input type="datetime-local" size="sm" autoFocus value={draft} onChange={(e) => setDraft(e.target.value)} aria-label="Act on it until" />
        <div className="flex gap-2">
          <Button size="sm" variant="primary" disabled={!valid} onClick={() => (onChange(when.toISOString()), setDraft(null))}>
            Save
          </Button>
          <Button size="sm" variant="ghost" onClick={() => setDraft(null)}>
            Cancel
          </Button>
        </div>
      </div>
    )
  }
  const over = isOver(memory, now)
  return (
    <>
      {!memory.act_until ? 'Any time' : over ? `Over since ${formatDateTime(memory.act_until)}` : `Until ${formatDateTime(memory.act_until)}`}
      <div className="mt-1 text-xs text-fg-subtle">
        {over ? 'Chats can still recall it, but suggestions and tasks don’t use it on their own.' : 'Suggestions and tasks can use it.'}
      </div>
      <div className="mt-1.5 flex gap-3">
        <button type="button" className={link} onClick={() => setDraft(toLocalInput(memory.act_until))}>
          {memory.act_until ? 'Change' : 'Set an end'}
        </button>
        {memory.act_until && (
          <button type="button" className={link} onClick={() => onChange(null)}>
            Remove the end
          </button>
        )}
      </div>
    </>
  )
}

function scopeOptions(names: string[], current: string) {
  const all = ['personal', 'work', 'always', ...names.filter((n) => !['personal', 'work', 'always'].includes(n))]
  if (!all.includes(current)) all.push(current)
  return all.map((n) => ({ value: n, label: scopeLabel(n), icon: <ScopeIcon scope={n} size={14} /> }))
}

function Row({ icon, label, children }: { icon: React.ReactNode; label: string; children: React.ReactNode }) {
  return (
    <div className="flex gap-3 px-3.5 py-3">
      <dt className="flex w-20 shrink-0 items-center gap-1.5 self-start pt-px text-xs text-fg-subtle">
        {icon}
        {label}
      </dt>
      <dd className="min-w-0 flex-1 text-fg">{children}</dd>
    </div>
  )
}
