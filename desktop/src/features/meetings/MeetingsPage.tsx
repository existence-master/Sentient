/** Meetings (#160): record a call on this computer, then read its summary, decisions, action items and transcript. */
import { IconAlertTriangle, IconArrowRight, IconListCheck, IconMicrophone, IconPencil, IconPlayerStopFilled, IconPlus, IconRefresh, IconTrash, IconUsers } from '@tabler/icons-react'
import { useEffect, useState } from 'react'
import { useNavigate, useParams } from 'react-router'
import { toast } from 'sonner'
import {
  Alert,
  Badge,
  Button,
  Card,
  ConfirmDialog,
  Dialog,
  EmptyState,
  Field,
  IconButton,
  Input,
  PageHeader,
  ScrollArea,
  Skeleton,
  Spinner
} from '@/components/ui'
import { needsSpeechPack, SpeechPackCard } from '@/features/voice/SpeechPack'
import { useMeeting, useMeetings, useMeetingTask, useRemoveMeeting, useRenameMeeting, useStopMeeting, useWriteNotes } from '@/hooks/meetings'
import { useSpeechPack } from '@/hooks/voice'
import { ApiError, errorMessage } from '@/lib/api'
import { modelShortName } from '@/lib/models'
import type { Meeting, MeetingAction, MeetingDetail, MeetingsOverview } from '@/lib/types'
import { cn, formatDateTime } from '@/lib/utils'
import { clock } from './RecordingBar'
import { cancelStarting, canHearOthers, StartCanceled, startRecording, useRecorder } from './recorder'

const BUSY: Partial<Record<Meeting['status'], string>> = {
  recording: 'Recording',
  transcribing: 'Writing down what was said',
  summarizing: 'Writing the notes'
}

const nameOf = (m: Meeting) => m.title || (m.status === 'recording' ? 'This meeting' : 'Untitled meeting')

export function MeetingsPage() {
  const { meetingId } = useParams()
  const { data, isLoading, isError, error, refetch } = useMeetings()
  const [asking, setAsking] = useState(false)
  const recording = useRecorder((s) => !!s.id || s.starting) || !!data?.recording
  const meetings = data?.meetings ?? []

  return (
    <div className="flex h-full flex-col">
      <PageHeader
        icon={<IconUsers />}
        title="Meetings"
        description="Record a call without a bot joining it. Sentient writes down what was said and what everybody agreed to do."
        actions={
          <Button variant="primary" disabled={recording || !data} onClick={() => setAsking(true)}>
            <IconMicrophone size={16} /> Record a meeting
          </Button>
        }
      />
      {isLoading ? (
        <div className="space-y-2 px-8">
          <Skeleton className="h-16" />
          <Skeleton className="h-16" />
        </div>
      ) : isError ? (
        <EmptyState
          icon={<IconAlertTriangle />}
          title="Couldn't load your meetings"
          description={errorMessage(error)}
          action={<Button onClick={() => void refetch()}>Try again</Button>}
        />
      ) : !meetings.length ? (
        <EmptyState
          icon={<IconUsers />}
          title="No meetings yet"
          description="Press Record a meeting when your next call starts. It works with any app, and nothing is recorded until you do."
        />
      ) : (
        <div className="flex min-h-0 flex-1 border-t border-border">
          <ScrollArea className="w-72 shrink-0 border-r border-border">
            <MeetingList meetings={meetings} selected={meetingId ?? meetings[0]!.id} />
          </ScrollArea>
          <ScrollArea className="min-w-0 flex-1">
            <MeetingView key={meetingId ?? meetings[0]!.id} id={meetingId ?? meetings[0]!.id} />
          </ScrollArea>
        </div>
      )}
      {data && <RecordDialog open={asking} onOpenChange={setAsking} overview={data} />}
    </div>
  )
}

function MeetingList({ meetings, selected }: { meetings: Meeting[]; selected: string }) {
  const navigate = useNavigate()
  return (
    <ul className="space-y-0.5 p-2">
      {meetings.map((m) => (
        <li key={m.id}>
          <button
            type="button"
            onClick={() => navigate(`/meetings/${m.id}`)}
            aria-current={m.id === selected}
            className={cn('w-full rounded-lg px-3 py-2 text-left transition-colors', m.id === selected ? 'bg-elevated' : 'hover:bg-elevated/60')}
          >
            <span className="block truncate text-sm font-medium text-fg">{nameOf(m)}</span>
            <span className="block truncate text-xs text-fg-subtle">
              {formatDateTime(m.started_at)}
              {m.minutes ? ` · ${m.minutes} min` : ''}
            </span>
            {BUSY[m.status] && (
              <Badge size="xs" tone={m.status === 'recording' ? 'danger' : 'info'} className="mt-1">
                {BUSY[m.status]}
              </Badge>
            )}
          </button>
        </li>
      ))}
    </ul>
  )
}

function RecordDialog({ open, onOpenChange, overview }: { open: boolean; onOpenChange: (o: boolean) => void; overview: MeetingsOverview }) {
  const navigate = useNavigate()
  const { data: pack } = useSpeechPack()
  const starting = useRecorder((s) => s.starting)
  const [title, setTitle] = useState('')
  const missing = needsSpeechPack(pack)
  const { model, here, cloud_backups: backups } = overview.notes_model
  const close = () => {
    cancelStarting()
    onOpenChange(false)
  }

  const start = () =>
    void startRecording(title.trim())
      .then((id) => {
        setTitle('')
        onOpenChange(false)
        navigate(`/meetings/${id}`)
      })
      .catch((err) => {
        if (!(err instanceof StartCanceled)) toast.error("Couldn't start recording", { description: errorMessage(err) })
      })

  return (
    <Dialog
      open={open}
      onOpenChange={(o) => (o ? onOpenChange(true) : close())}
      title="Record a meeting"
      footer={
        <>
          <Button variant="ghost" onClick={close}>
            Cancel
          </Button>
          <Button variant="primary" disabled={missing} loading={starting} onClick={start}>
            Start recording
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        {missing && <SpeechPackCard />}
        <Field label="Name" description="Leave it empty and Sentient finds one." htmlFor="meeting-title">
          <Input id="meeting-title" value={title} maxLength={120} placeholder="Weekly with the team" onChange={(e) => setTitle(e.target.value)} />
        </Field>
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-fg-muted">
          <li>
            {canHearOthers()
              ? 'Your microphone and everything this computer plays are recorded, so close other videos and music.'
              : 'Only your microphone is recorded on this system for now. Use speakers, so the others can be heard too.'}
          </li>
          <li>The sound becomes text on this computer and is never saved or sent anywhere.</li>
          <li>
            {here
              ? `The notes are written on this computer by ${modelShortName(model)}.`
              : `To write the notes, the text of the meeting goes to ${modelShortName(model)}, the model you chose for chats.`}
            {backups.length > 0 && ` If that model fails, the text goes to ${backups.map(modelShortName).join(' or ')}, your backup.`}
          </li>
        </ul>
        <Alert tone="warning" icon={<IconAlertTriangle />}>
          Tell everybody on the call that you are recording. In many places the law asks for it.
        </Alert>
      </div>
    </Dialog>
  )
}

function MeetingView({ id }: { id: string }) {
  const { data: m, isLoading, error, refetch } = useMeeting(id)
  const [removing, setRemoving] = useState(false)
  const navigate = useNavigate()
  const remove = useRemoveMeeting()
  const again = useWriteNotes()
  const stop = useStopMeeting()
  // recorded by a device or another window: the bar with Stop is not here
  const elsewhere = useRecorder((s) => s.id !== id)

  if (isLoading)
    return (
      <div className="space-y-3 p-8">
        <Skeleton className="h-8 w-64" />
        <Skeleton className="h-24" />
      </div>
    )
  if (!m && error instanceof ApiError && error.status === 404)
    return <EmptyState icon={<IconUsers />} title="This meeting is gone" description="It was removed." />
  if (!m)
    return (
      <EmptyState
        icon={<IconAlertTriangle />}
        title="Couldn't load this meeting"
        description={errorMessage(error)}
        action={<Button onClick={() => void refetch()}>Try again</Button>}
      />
    )

  const busy = BUSY[m.status]
  const notes = m.status !== 'recording' && !!(m.summary || m.decisions.length || m.actions.length)
  return (
    <article className="mx-auto max-w-3xl space-y-6 px-8 py-6">
      <header className="flex items-start gap-2">
        <div className="min-w-0 flex-1">
          <Title meeting={m} />
          <p className="mt-0.5 text-sm text-fg-subtle">
            {formatDateTime(m.started_at)}
            {m.minutes ? ` · ${m.minutes} min` : ''}
            {m.device ? ` · recorded by ${m.device}` : !m.others && ' · only your microphone'}
          </p>
        </div>
        {m.status === 'recording' && elsewhere && (
          <Button
            size="sm"
            variant="danger"
            loading={stop.isPending}
            onClick={() => stop.mutate(m.id, { onError: (e) => toast.error("Couldn't end the recording", { description: errorMessage(e) }) })}
          >
            <IconPlayerStopFilled size={14} /> Stop
          </Button>
        )}
        {!busy && m.lines.length > 0 && (
          <IconButton
            label="Write the notes again"
            icon={<IconRefresh size={16} />}
            disabled={again.isPending}
            onClick={() => again.mutate(m.id, { onError: (e) => toast.error("Couldn't write the notes", { description: errorMessage(e) }) })}
          />
        )}
        {m.status !== 'recording' && <IconButton label="Remove" icon={<IconTrash size={16} />} onClick={() => setRemoving(true)} />}
      </header>

      {busy && m.status !== 'recording' && (
        <p className="flex items-center gap-2 text-sm text-fg-muted">
          <Spinner size={14} /> {busy}...
        </p>
      )}
      {m.error && (
        <Alert tone="warning" icon={<IconAlertTriangle />}>
          {m.error}
        </Alert>
      )}
      {m.missed_seconds > 0 && (
        <p className="text-sm text-fg-subtle">About {m.missed_seconds} seconds of speech could not be written down.</p>
      )}

      {notes && (
        <>
          {m.summary && (
            <Section title="Summary">
              <p className="whitespace-pre-wrap text-sm leading-relaxed text-fg">{m.summary}</p>
              {!m.others && (
                <p className="mt-2 text-xs text-fg-subtle">One microphone heard everybody, so check who promised what in this summary.</p>
              )}
            </Section>
          )}
          {m.decisions.length > 0 && (
            <Section title="Decided">
              <ul className="list-disc space-y-1 pl-5 text-sm text-fg">
                {m.decisions.map((d, i) => (
                  <li key={i}>{d}</li>
                ))}
              </ul>
            </Section>
          )}
          {m.actions.length > 0 && (
            <Section title="To do">
              <Card className="divide-y divide-border">
                {m.actions.map((a) => (
                  <ActionRow key={a.id} meetingId={m.id} action={a} />
                ))}
              </Card>
            </Section>
          )}
        </>
      )}

      <Section title="What was said">
        {m.lines.length ? (
          <ol className="space-y-2.5">
            {m.lines.map((l, i) => (
              <li key={i} className="flex gap-3 text-sm">
                <span className="w-12 shrink-0 pt-px text-right text-xs tabular-nums text-fg-subtle">{clock(l.at_ms)}</span>
                {/* without the call's own sound, one microphone heard everybody */}
                {m.others && (
                  <span className={cn('w-12 shrink-0 font-medium', l.track === 'you' ? 'text-accent-text' : 'text-fg-muted')}>
                    {l.track === 'you' ? 'You' : 'Others'}
                  </span>
                )}
                <span className="min-w-0 flex-1 text-fg">{l.text}</span>
              </li>
            ))}
          </ol>
        ) : (
          <p className="text-sm text-fg-subtle">
            {m.status === 'recording' ? 'What is said appears here a few seconds later.' : 'Nothing was written down.'}
          </p>
        )}
      </Section>

      <ConfirmDialog
        open={removing}
        onOpenChange={setRemoving}
        title="Remove this meeting?"
        description="Its notes and transcript are deleted. Tasks you made from it stay."
        confirmLabel="Remove"
        onConfirm={async () => {
          try {
            await remove.mutateAsync(m.id)
            navigate('/meetings')
          } catch (e) {
            toast.error("Couldn't remove it", { description: errorMessage(e) })
          }
        }}
      />
    </article>
  )
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section>
      <h3 className="mb-2 text-sm font-semibold text-fg">{title}</h3>
      {children}
    </section>
  )
}

function Title({ meeting }: { meeting: MeetingDetail }) {
  const rename = useRenameMeeting()
  const [editing, setEditing] = useState(false)
  const [text, setText] = useState(meeting.title)
  useEffect(() => setText(meeting.title), [meeting.title])

  const save = () => {
    setEditing(false)
    if (text.trim() === meeting.title) return
    rename.mutate({ id: meeting.id, title: text.trim() }, { onError: (e) => toast.error("Couldn't rename it", { description: errorMessage(e) }) })
  }
  if (editing)
    return (
      <Input
        autoFocus
        value={text}
        maxLength={120}
        aria-label="Name"
        onChange={(e) => setText(e.target.value)}
        onBlur={save}
        onKeyDown={(e) => {
          if (e.key === 'Enter') save()
          if (e.key === 'Escape') {
            setText(meeting.title)
            setEditing(false)
          }
        }}
      />
    )
  return (
    <h2 className="group flex items-center gap-1.5 text-lg font-semibold text-fg">
      <span className="truncate">{nameOf(meeting)}</span>
      <IconButton
        size="sm"
        label="Rename"
        icon={<IconPencil size={14} />}
        className="opacity-0 focus-visible:opacity-100 group-hover:opacity-100"
        onClick={() => setEditing(true)}
      />
    </h2>
  )
}

function ActionRow({ meetingId, action }: { meetingId: string; action: MeetingAction }) {
  const navigate = useNavigate()
  const make = useMeetingTask()
  const about = [action.who, action.due].filter(Boolean).join(' · ')
  return (
    <div className="flex items-center gap-3 px-3.5 py-2.5">
      <IconListCheck size={16} className="shrink-0 text-fg-subtle" />
      <div className="min-w-0 flex-1">
        <div className="text-sm text-fg">{action.what}</div>
        {about && <div className="text-xs text-fg-subtle">{about}</div>}
      </div>
      {action.task_id ? (
        <Button size="xs" variant="ghost" onClick={() => navigate(`/tasks?task=${encodeURIComponent(action.task_id!)}`)}>
          Open task <IconArrowRight size={13} />
        </Button>
      ) : (
        <Button
          size="xs"
          variant="secondary"
          loading={make.isPending}
          onClick={() =>
            make.mutate(
              { id: meetingId, actionId: action.id },
              {
                onSuccess: () => toast.success('Task made', { description: 'Sentient plans it and asks you before it starts.' }),
                onError: (e) => toast.error("Couldn't make the task", { description: errorMessage(e) })
              }
            )
          }
        >
          <IconPlus size={13} /> Make a task
        </Button>
      )}
    </div>
  )
}
