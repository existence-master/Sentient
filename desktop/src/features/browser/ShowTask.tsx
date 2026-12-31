import { IconSchool } from '@tabler/icons-react'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router'
import { toast } from 'sonner'
import { Button, Input, StatusDot } from '@/components/ui'
import { errorMessage } from '@/lib/api'
import type { BrowserRecording } from '@/lib/types'
import { useBrowserActions } from './state'

/**
 * "Show Sentient a task" (#166): start it, watch the steps come in, then save them as a skill or throw them away.
 * The engine's status update swaps these two cards before the request returns, and mutate()'s callbacks don't run for a
 * card that is gone. So the messages wait for mutateAsync's promise instead.
 */
export function ShowTask({ recording, profile, disabled }: { recording?: BrowserRecording; profile?: string; disabled?: boolean }) {
  return recording ? <Watching recording={recording} /> : <Start profile={profile} disabled={disabled} />
}

function Start({ profile, disabled }: { profile?: string; disabled?: boolean }) {
  const { startRecording } = useBrowserActions()
  const [url, setUrl] = useState('')
  const start = () => {
    const raw = url.trim()
    if (!raw || disabled || startRecording.isPending) return
    startRecording.mutateAsync({ url: /^https?:\/\//i.test(raw) ? raw : `https://${raw}`, profile }).then(
      () => toast.success('Sentient is watching', { description: 'Do the task once in the window that opened, then come back here and press Done.' }),
      (e) => toast.error("Couldn't start", { description: errorMessage(e) })
    )
  }
  return (
    <section className="rounded-xl border border-border bg-elevated/40 p-4">
      <div className="flex items-start gap-3">
        <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-accent/10 text-accent-text">
          <IconSchool size={17} />
        </div>
        <div className="min-w-0">
          <div className="text-sm font-medium text-fg">Show Sentient a task</div>
          <p className="mt-1 text-xs leading-relaxed text-fg-muted">
            Do something on a website once, and Sentient learns the steps so it can do them again with other details. If the site needs you to sign in, do
            that first, below. Passwords, card numbers and codes are never recorded.
          </p>
        </div>
      </div>
      <div className="mt-3 space-y-2">
        <Input
          size="sm"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && start()}
          placeholder="Website to start on"
          aria-label="Website to start on"
        />
        <Button size="sm" className="w-full" loading={startRecording.isPending} disabled={disabled || !url.trim()} leftIcon={<IconSchool size={14} />} onClick={start}>
          Show a task
        </Button>
      </div>
    </section>
  )
}

function Watching({ recording }: { recording: BrowserRecording }) {
  const { saveRecording, discardRecording } = useBrowserActions()
  const navigate = useNavigate()
  const [about, setAbout] = useState('')
  const list = useRef<HTMLOListElement>(null)
  const { active, steps, warnings } = recording
  const saving = saveRecording.isPending || !!recording.saving // the panel may have been closed and opened meanwhile

  useEffect(() => {
    list.current?.scrollTo({ top: list.current.scrollHeight })
  }, [steps.length])

  const save = () =>
    saveRecording.mutateAsync(about.trim()).then(
      (s) =>
        toast.success(`Saved as ${s.name}`, {
          description: 'Read the steps and approve it, then ask Sentient to do the task.',
          action: { label: 'Review', onClick: () => navigate(`/skills?tab=pending&focus=${encodeURIComponent(s.name)}`) }
        }),
      (e) => toast.error("Couldn't save it", { description: errorMessage(e) })
    )

  return (
    <section className="rounded-xl border border-accent/40 bg-accent/5 p-4" aria-label="Showing a task">
      <div className="flex items-center gap-2 text-sm font-medium text-fg">
        <StatusDot tone={active ? 'danger' : 'neutral'} pulse={active} />
        {active ? 'Watching what you do' : 'Finished watching'}
      </div>
      <p className="mt-1 text-xs leading-relaxed text-fg-muted">
        {active
          ? `Do the task in the browser window, then press Done. Sentient stops by itself after ${recording.max_minutes} minutes.`
          : 'Save the steps as a skill, or throw them away.'}
      </p>
      <ol ref={list} className="mt-3 max-h-56 list-decimal space-y-1 overflow-y-auto pl-5 text-xs text-fg-muted" aria-live="polite">
        {steps.map((step, i) => (
          <li key={i} className="break-words">
            {step}
          </li>
        ))}
      </ol>
      {warnings.map((w) => (
        <p key={w} className="mt-2 text-xs text-warning">
          {w}
        </p>
      ))}
      <Input
        size="sm"
        className="mt-3"
        value={about}
        onChange={(e) => setAbout(e.target.value)}
        placeholder="What is it for? For example: find a train"
        aria-label="What is it for?"
      />
      <div className="mt-2 flex gap-2">
        <Button size="sm" variant="primary" className="flex-1" loading={saving} disabled={steps.length < 2} onClick={save}>
          {active ? 'Done' : 'Save as a skill'}
        </Button>
        <Button
          size="sm"
          variant="ghost"
          loading={discardRecording.isPending}
          disabled={saving}
          onClick={() => discardRecording.mutate(undefined, { onError: (e) => toast.error("Couldn't discard it", { description: errorMessage(e) }) })}
        >
          Discard
        </Button>
      </div>
    </section>
  )
}
