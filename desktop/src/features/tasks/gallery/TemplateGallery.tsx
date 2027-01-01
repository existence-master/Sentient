/** Ready tasks (#184): pick one, fill in its blanks, and it is made like a task you typed. */
import {
  IconBook, IconCalendar, IconCalendarWeek, IconEye, IconFileImport, IconMail, IconMailForward, IconNews, IconPencil, IconPlane, IconPlugConnected,
  IconRefresh, IconScale, IconSparkles, IconTag, IconUmbrella, type Icon
} from '@tabler/icons-react'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router'
import { toast } from 'sonner'
import { Alert, Button, Dialog, Field, Input, Skeleton } from '@/components/ui'
import { useConfig } from '@/hooks/core'
import { useTaskTemplates } from '@/hooks/tasks'
import { errorMessage } from '@/lib/api'
import type { TaskTemplate } from '@/lib/types'
import { useTaskOps } from '../useTaskOps'
import { byCategory, fillPrompt, missingBlanks, promptParts, startValues } from './prompt'

const ICONS: Record<string, Icon> = {
  mail: IconMail, calendar: IconCalendar, 'calendar-week': IconCalendarWeek, 'mail-forward': IconMailForward, tag: IconTag, eye: IconEye, news: IconNews,
  umbrella: IconUmbrella, scale: IconScale, plane: IconPlane, book: IconBook
}

/** Whether plans wait for the user (Settings, "Approve plans before they run"). Undefined while that isn't known: then nothing is promised. */
const useAsks = () => useConfig().data?.tasks.require_plan_approval

export function TemplateGallery({ open, onOpenChange, onOpenFile }: { open: boolean; onOpenChange: (o: boolean) => void; onOpenFile: () => void }) {
  const templates = useTaskTemplates(open)
  const asks = useAsks()
  const [picked, setPicked] = useState<TaskTemplate | null>(null)
  const close = (o: boolean) => {
    onOpenChange(o)
    if (!o) setPicked(null)
  }
  if (picked) return <TemplateForm key={picked.id} template={picked} open={open} onBack={() => setPicked(null)} onDone={() => close(false)} onOpenChange={close} />
  return (
    <Dialog
      open={open}
      onOpenChange={close}
      size="xl"
      title="Ready tasks"
      description={`Pick one to start with. You can change every word${asks ? ', and Sentient shows you its plan before it runs' : ''}.`}
      footer={
        <>
          <span className="mr-auto text-xs text-fg-subtle">Someone sent you a task?</span>
          <Button variant="secondary" leftIcon={<IconFileImport size={15} />} onClick={onOpenFile}>
            Open a task file
          </Button>
        </>
      }
    >
      {templates.isLoading ? (
        <div className="grid gap-2.5 sm:grid-cols-2">
          {Array.from({ length: 6 }, (_, i) => (
            <Skeleton key={i} className="h-18 rounded-xl" />
          ))}
        </div>
      ) : templates.isError ? (
        <Alert tone="danger" title="Couldn't load the ready tasks" action={<Button size="sm" leftIcon={<IconRefresh size={14} />} onClick={() => void templates.refetch()}>Try again</Button>}>
          {errorMessage(templates.error)}
        </Alert>
      ) : (
        <div className="max-h-[60vh] space-y-5 overflow-y-auto pr-1">
          {byCategory(templates.data ?? []).map(([category, items]) => (
            <section key={category} aria-label={category}>
              <h3 className="mb-2 text-xs font-medium text-fg-subtle">{category}</h3>
              <div className="grid gap-2.5 sm:grid-cols-2">
                {items.map((t) => (
                  <TemplateCard key={t.id} template={t} onPick={() => setPicked(t)} />
                ))}
              </div>
            </section>
          ))}
        </div>
      )}
    </Dialog>
  )
}

function TemplateCard({ template: t, onPick }: { template: TaskTemplate; onPick: () => void }) {
  const TemplateIcon = ICONS[t.icon] ?? IconSparkles
  const missing = t.needs.filter((n) => !n.connected)
  return (
    <button
      type="button"
      onClick={onPick}
      className="group flex gap-3 rounded-xl border border-border bg-surface p-3.5 text-left transition-colors hover:border-border-strong hover:bg-elevated"
    >
      <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-accent/10 text-accent-text">
        <TemplateIcon size={17} />
      </span>
      <span className="min-w-0">
        <span className="block text-sm font-medium text-fg">{t.title}</span>
        <span className="mt-0.5 block text-xs leading-relaxed text-fg-muted">{t.summary}</span>
        {missing.length > 0 && (
          <span className="mt-1.5 flex items-center gap-1 text-2xs text-fg-subtle">
            <IconPlugConnected size={12} /> Needs {missing.map((n) => n.name).join(' and ')}
          </span>
        )}
      </span>
    </button>
  )
}

function TemplateForm({ template: t, open, onBack, onDone, onOpenChange }: { template: TaskTemplate; open: boolean; onBack: () => void; onDone: () => void; onOpenChange: (o: boolean) => void }) {
  const [values, setValues] = useState(() => startValues(t))
  const ops = useTaskOps()
  const navigate = useNavigate()
  const asks = useAsks()
  const shown = useRef(false)
  useEffect(() => {
    shown.current = true
    return () => {
      shown.current = false
    }
  }, [])
  const missing = missingBlanks(t, values)
  const apps = t.needs.filter((n) => !n.connected)

  const create = async () => {
    if (missing.length || ops.isBusy('create')) return
    const task = await ops.create({ prompt: fillPrompt(t.prompt, values) })
    if (!task) return
    if (shown.current) onDone() // else the gallery was closed meanwhile, and may show another one
    toast.success('Sentient is planning your task', {
      description: asks === undefined ? undefined : asks ? "You'll be asked to approve the plan before it runs." : 'It starts by itself when the plan is ready.',
      action: { label: 'Open', onClick: () => navigate(`/tasks?task=${encodeURIComponent(task.task_id)}`) }
    })
  }
  const edit = () => {
    onDone()
    window.dispatchEvent(new CustomEvent('sentient:new-task', { detail: fillPrompt(t.prompt, values) }))
  }

  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title={t.title}
      description={t.summary}
      footer={
        <>
          <Button variant="ghost" className="mr-auto" disabled={ops.isBusy('create')} onClick={onBack}>
            Back
          </Button>
          <Button variant="secondary" leftIcon={<IconPencil size={15} />} onClick={edit}>
            Change the words
          </Button>
          <Button variant="primary" disabled={!!missing.length} loading={ops.isBusy('create')} onClick={() => void create()}>
            Create task
          </Button>
        </>
      }
    >
      <form
        className="space-y-4"
        onSubmit={(e) => {
          e.preventDefault()
          void create()
        }}
      >
        <div className="grid gap-3 sm:grid-cols-2">
          {t.blanks.map((b, i) => (
            <Field key={b.id} label={b.label} htmlFor={`blank-${b.id}`} className={!b.value ? 'sm:col-span-2' : undefined}>
              <Input id={`blank-${b.id}`} autoFocus={i === 0} placeholder={b.example} value={values[b.id]} onChange={(e) => setValues((v) => ({ ...v, [b.id]: e.target.value }))} />
            </Field>
          ))}
        </div>
        <p className="rounded-xl border border-border bg-surface px-3.5 py-3 text-sm leading-relaxed text-fg-muted" aria-label="The task">
          {promptParts(t.prompt).map((p, i) =>
            'blank' in p ? (
              <span key={i} className={values[p.blank]?.trim() ? 'font-medium text-fg' : 'text-fg-faint'}>
                {values[p.blank]?.trim() || `(${(t.blanks.find((b) => b.id === p.blank)?.label ?? '').toLowerCase()})`}
              </span>
            ) : (
              <span key={i}>{p.text}</span>
            )
          )}
        </p>
        {apps.length > 0 && (
          <Alert tone="warning" title={`Connect ${apps.map((n) => n.name).join(' and ')} first`} action={<Button size="sm" type="button" onClick={() => navigate('/integrations')}>Connect</Button>}>
            This task can't do its work without {apps.length > 1 ? 'them' : 'it'}.
          </Alert>
        )}
        <button type="submit" className="hidden" aria-hidden tabIndex={-1} />
      </form>
    </Dialog>
  )
}
