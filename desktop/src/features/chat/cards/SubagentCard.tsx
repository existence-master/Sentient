import { IconChevronRight, IconClockHour4, IconUserBolt, IconUsersGroup } from '@tabler/icons-react'
import { AnimatePresence, motion } from 'motion/react'
import { useState } from 'react'
import { useParams } from 'react-router'
import { toast } from 'sonner'
import { Badge, Button, Markdown } from '@/components/ui'
import { errorMessage } from '@/lib/api'
import { wasDenied, type ToolCallView } from '@/lib/chatFold'
import type { DelegateResult, Subagent, SubagentStatus } from '@/lib/types'
import { cn, safeJsonParse } from '@/lib/utils'
import { coordinatorProgress, partStatus } from '../helpers'
import { useCancelSubagent, useResumeSubagent, useSessionSubagents, useSubagent } from '../subagents'
import { asRecord, DeclinedText, Shimmer, StatusGlyph } from './bits'

export const isSubagentTool = (name: string) => name === 'delegate_task' || name === 'delegate_tasks' || name === 'coordinate_goal'

type HelperStatus = SubagentStatus | 'awaiting_result' | 'unknown'

function statusFromTool(tool: ToolCallView): HelperStatus {
  if (tool.status === 'running' || tool.status === 'awaiting_approval') return 'running'
  if (tool.status === 'awaiting_result') return 'awaiting_result'
  if (tool.status === 'error') return 'error'
  if (tool.status === 'denied' || tool.status === 'cancelled') return 'cancelled'
  return 'completed'
}

/** Helpers of a call whose result never arrived, because Sentient closed while they worked (#577). */
function useCutOffHelpers(tool: ToolCallView): Subagent[] {
  const { sessionId } = useParams()
  const lost = tool.status === 'awaiting_result' || tool.status === 'cancelled' || tool.status === 'error'
  const { data } = useSessionSubagents(lost ? sessionId : undefined)
  return lost ? (data ?? []).filter((s) => s.parent_call_id === tool.callId) : []
}

/** `delegate_task` / `delegate_tasks` / `coordinate_goal` (§10): helpers working on part of the request. */
export function SubagentCard({ tool }: { tool: ToolCallView }) {
  const args = tool.arguments as { goal?: string; background?: boolean }
  const cutOff = useCutOffHelpers(tool)
  if (tool.status === 'denied' || wasDenied(tool.result)) {
    return (
      <div className="flex items-center gap-3 rounded-xl border border-border bg-surface px-3.5 py-2.5">
        <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-warning/12 text-warning">
          {tool.name !== 'delegate_task' ? <IconUsersGroup size={17} /> : <IconUserBolt size={17} />}
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-medium">
            <DeclinedText tool={tool} />
          </div>
          <div className="text-xs text-fg-subtle">No helper was started, so nothing changed</div>
        </div>
        <StatusGlyph status="denied" />
      </div>
    )
  }
  if (tool.name === 'delegate_tasks') return <SubagentGroup tool={tool} />
  const res = asRecord<DelegateResult>(tool.result)
  const split = tool.name === 'coordinate_goal'
  if (split && (res?.parts || cutOff[0]?.kind === 'coordinator' || (!res && statusFromTool(tool) === 'running')))
    return <CoordinatorCard tool={tool} result={res} cutOff={cutOff[0]} />
  return (
    <HelperRow
      goal={args.goal ?? 'A helper task'}
      background={split ? res?.status === 'running' : !!args.background}
      subagentId={res?.subagent_id ?? tool.progress?.subagent?.subagentId ?? cutOff[0]?.subagent_id}
      lost={cutOff.length > 0}
      status={res?.status ?? statusFromTool(tool)}
      summary={res?.summary ?? null}
      error={res?.error ?? (tool.status === 'error' && typeof tool.result === 'string' ? tool.result : null)}
      messages={tool.progress?.subagent?.messages ?? []}
    />
  )
}

function HelperRow({
  goal,
  background,
  subagentId,
  status: initialStatus,
  summary: initialSummary,
  error,
  messages,
  lost,
  nested
}: {
  goal: string
  background: boolean
  subagentId?: string
  status: HelperStatus
  summary: string | null
  error: string | null
  messages: string[]
  /** The reply that waited for it is gone: show what the helper itself says. */
  lost?: boolean
  nested?: boolean
}) {
  // Background helpers keep going after the tool returns: follow them through the subagent API/events.
  const follow = !!subagentId && (background || lost || initialStatus === 'running')
  const sub = useSubagent(follow ? subagentId : undefined)
  const cancel = useCancelSubagent()
  const resume = useResumeSubagent()
  const [open, setOpen] = useState(false)
  const canResume = !!sub.data?.can_resume
  const status = sub.data?.status ?? initialStatus
  const summary = sub.data?.summary ?? initialSummary
  const steps = sub.data?.tool_calls ?? (messages.length || undefined)
  const running = status === 'running'
  const latest = messages[messages.length - 1]

  const subline =
    status === 'running'
      ? null
      : canResume
        ? 'Stopped when Sentient restarted'
      : status === 'completed'
        ? `Done${steps ? ` after ${steps} ${steps === 1 ? 'step' : 'steps'}` : ''}`
        : status === 'cancelled'
          ? 'Stopped'
          : status === 'awaiting_result'
            ? 'Waiting for result'
            : status === 'unknown'
            ? 'How this part went is no longer listed'
            : (sub.data?.error ?? error ?? 'Ran into a problem')

  return (
    <div className={cn(!nested && 'overflow-hidden rounded-xl border border-border bg-surface')}>
      <div className={cn('flex items-center gap-3', nested ? 'px-3 py-2' : 'px-3.5 py-2.5')}>
        <div
          className={cn(
            'relative flex shrink-0 items-center justify-center rounded-lg',
            nested ? 'size-6.5' : 'size-8',
            status === 'error' && !canResume ? 'bg-danger/10 text-danger' : 'bg-accent/10 text-accent-text'
          )}
        >
          <IconUserBolt size={nested ? 14 : 17} />
          {running && <span className="absolute -right-0.5 -top-0.5 size-2 animate-pulse rounded-full bg-accent ring-2 ring-surface" />}
        </div>
        <div className="min-w-0 flex-1">
          {!nested && <div className="text-2xs font-medium uppercase tracking-wide text-fg-subtle">{background ? 'Helper in the background' : 'Helper'}</div>}
          <div className={cn('text-fg', nested ? 'truncate text-xs' : 'line-clamp-2 text-sm font-medium')}>{goal}</div>
          <div className={cn('truncate text-xs', status === 'error' && !canResume ? 'text-danger' : 'text-fg-subtle')}>
            {running ? (
              <Shimmer>{latest ?? (background ? 'Working in the background' : 'Working on it')}</Shimmer>
            ) : (
              subline
            )}
            {running && steps ? <span className="text-fg-faint"> · {steps} steps so far</span> : null}
          </div>
        </div>
        {background && running && !nested && (
          <Badge size="xs" icon={<IconClockHour4 />}>
            Keeps going if you leave
          </Badge>
        )}
        {running && subagentId && (
          <Button
            size="xs"
            variant="ghost"
            loading={cancel.isPending}
            onClick={() =>
              cancel.mutate(subagentId, { onError: (e) => toast.error("Couldn't stop the helper", { description: errorMessage(e) }) })
            }
          >
            Stop
          </Button>
        )}
        {canResume && subagentId && (
          <Button size="xs" variant="secondary" loading={resume.isPending} onClick={() => resume.mutate(subagentId)}>
            Carry on
          </Button>
        )}
        {!running && summary && (
          <button
            type="button"
            onClick={() => setOpen((o) => !o)}
            aria-expanded={open}
            className="flex h-7 items-center gap-1 rounded-md px-2 text-xs text-fg-subtle transition-colors hover:bg-hover hover:text-fg"
          >
            {open ? 'Hide' : 'What it found'}
            <IconChevronRight size={13} className={cn('transition-transform', open && 'rotate-90')} />
          </button>
        )}
      </div>
      <AnimatePresence initial={false}>
        {open && summary && (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }} className="overflow-hidden">
            <div className={cn('border-t border-border bg-sunken/35 py-3 text-sm', nested ? 'px-3' : 'px-4')}>
              <Markdown>{summary}</Markdown>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

function SubagentGroup({ tool }: { tool: ToolCallView }) {
  const tasks = ((tool.arguments as { tasks?: Array<{ goal?: string }> }).tasks ?? []).map((t) => t.goal ?? 'A helper task')
  const raw = typeof tool.result === 'string' ? safeJsonParse<unknown>(tool.result, null) : tool.result
  const list: DelegateResult[] = Array.isArray(raw)
    ? (raw as DelegateResult[])
    : Array.isArray((raw as { results?: unknown })?.results)
      ? ((raw as { results: DelegateResult[] }).results)
      : []
  const fallback = statusFromTool(tool)
  const cutOff = useCutOffHelpers(tool).slice().reverse() // oldest first, as they were asked for
  // each row gets a helper of its own: two may have been asked for with the same goal
  const left = [...cutOff]
  const lostIds = tasks.map((goal) => {
    const i = left.findIndex((s) => s.goal === goal.trim())
    return i === -1 ? undefined : left.splice(i, 1)[0].subagent_id
  })
  const finished = fallback === 'completed'
  const done = list.filter((r) => r?.status === 'completed').length
  return (
    <div className="overflow-hidden rounded-xl border border-border bg-surface">
      <div className="flex items-center gap-3 px-3.5 py-2.5">
        <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-accent/10 text-accent-text">
          <IconUsersGroup size={17} />
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-medium text-fg">
            {fallback === 'running' ? <Shimmer>{`${tasks.length} helpers working in parallel`}</Shimmer> : `${tasks.length} helpers${finished ? ' worked in parallel' : ''}`}
          </div>
          {finished && <div className="text-xs text-fg-subtle">{done || tasks.length} finished</div>}
        </div>
      </div>
      <div className="divide-y divide-border border-t border-border">
        {tasks.map((goal, i) => (
          <HelperRow
            key={i}
            nested
            goal={goal}
            background={false}
            subagentId={list[i]?.subagent_id ?? lostIds[i]}
            lost={cutOff.length > 0}
            status={list[i]?.status ?? fallback}
            summary={list[i]?.summary ?? null}
            error={list[i]?.error ?? null}
            messages={[]}
          />
        ))}
      </div>
    </div>
  )
}

/** `coordinate_goal` (#109): a goal split into parts, a helper on each, and one answer that is posted to the chat. */
function CoordinatorCard({ tool, result, cutOff }: { tool: ToolCallView; result: DelegateResult | null; cutOff?: Subagent }) {
  const { sessionId } = useParams()
  const id = result?.subagent_id ?? cutOff?.subagent_id
  const sub = useSubagent(id).data ?? cutOff
  const { data } = useSessionSubagents(id ? sessionId : undefined)
  const cancel = useCancelSubagent()
  const resume = useResumeSubagent()
  const helpers = (data ?? []).filter((s) => !!id && s.parent_call_id === id).reverse() // oldest first
  const parts = result?.parts ?? helpers.map((h) => h.goal)
  const status: HelperStatus = sub?.status ?? result?.status ?? statusFromTool(tool)
  const canResume = !!sub?.can_resume
  const running = status === 'running'
  const progress = coordinatorProgress(parts.length, helpers)
  return (
    <div className="overflow-hidden rounded-xl border border-border bg-surface">
      <div className="flex items-center gap-3 px-3.5 py-2.5">
        <div
          className={cn(
            'relative flex size-8 shrink-0 items-center justify-center rounded-lg',
            status === 'error' && !canResume ? 'bg-danger/10 text-danger' : 'bg-accent/10 text-accent-text'
          )}
        >
          <IconUsersGroup size={17} />
          {running && <span className="absolute -right-0.5 -top-0.5 size-2 animate-pulse rounded-full bg-accent ring-2 ring-surface" />}
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-2xs font-medium uppercase tracking-wide text-fg-subtle">{parts.length ? `${parts.length} helpers, one answer` : 'Helpers'}</div>
          <div className="line-clamp-2 text-sm font-medium text-fg">{(tool.arguments as { goal?: string }).goal ?? 'A big goal'}</div>
          <div className={cn('truncate text-xs', status === 'error' && !canResume ? 'text-danger' : 'text-fg-subtle')}>
            {running ? (
              <Shimmer>{parts.length ? progress : 'Splitting it into parts'}</Shimmer>
            ) : canResume ? (
              'Stopped when Sentient restarted'
            ) : status === 'completed' ? (
              'Done'
            ) : status === 'cancelled' ? (
              'Stopped'
            ) : status === 'awaiting_result' ? (
              'Waiting for result'
            ) : (
              (sub?.error ?? result?.error ?? 'Ran into a problem')
            )}
          </div>
        </div>
        {running && id && (
          <>
            <Badge size="xs" icon={<IconClockHour4 />}>
              Keeps going if you leave
            </Badge>
            <Button
              size="xs"
              variant="ghost"
              loading={cancel.isPending}
              onClick={() => cancel.mutate(id, { onError: (e) => toast.error("Couldn't stop the helpers", { description: errorMessage(e) }) })}
            >
              Stop
            </Button>
          </>
        )}
        {canResume && id && (
          <Button size="xs" variant="secondary" loading={resume.isPending} onClick={() => resume.mutate(id)}>
            Carry on
          </Button>
        )}
      </div>
      {parts.length > 0 && (
        <div className="divide-y divide-border border-t border-border">
          {parts.map((goal, i) => {
            const helper = helpers.find((h) => h.goal === goal)
            return (
              <HelperRow
                key={i}
                nested
                goal={goal}
                background={false}
                subagentId={helper?.subagent_id}
                status={partStatus(helper, running)}
                summary={helper?.summary ?? null}
                error={helper?.error ?? null}
                messages={[]}
              />
            )
          })}
        </div>
      )}
    </div>
  )
}
