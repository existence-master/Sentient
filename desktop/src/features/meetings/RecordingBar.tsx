/** Shown on every page while this window records a meeting (#160), with Stop. */
import { IconPlayerStopFilled } from '@tabler/icons-react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'
import { toast } from 'sonner'
import { Button } from '@/components/ui'
import { errorMessage } from '@/lib/api'
import type { MeetingTrack } from '@/lib/types'
import { canHearOthers, stopRecording, useRecorder } from './recorder'

export function clock(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000))
  const pad = (n: number) => String(n).padStart(2, '0')
  return s >= 3600 ? `${Math.floor(s / 3600)}:${pad(Math.floor(s / 60) % 60)}:${pad(s % 60)}` : `${Math.floor(s / 60)}:${pad(s % 60)}`
}

function Level({ track, label }: { track: MeetingTrack; label: string }) {
  const level = useRecorder((s) => s.levels[track])
  return (
    <span className="flex items-center gap-1.5 text-xs text-fg-muted">
      {label}
      <span className="h-1.5 w-12 overflow-hidden rounded-full bg-border">
        <span className="block h-full rounded-full bg-danger transition-[width] duration-100" style={{ width: `${Math.min(100, level * 400)}%` }} />
      </span>
    </span>
  )
}

export function RecordingBar() {
  const id = useRecorder((s) => s.id)
  const startedAt = useRecorder((s) => s.startedAt)
  const stopping = useRecorder((s) => s.stopping)
  const problem = useRecorder((s) => s.problem)
  const navigate = useNavigate()
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    if (!id) return
    setNow(Date.now())
    const t = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(t)
  }, [id])
  useEffect(() => {
    if (!problem) return
    toast.warning('The recording ended', { description: problem })
    useRecorder.setState({ problem: null })
  }, [problem])
  if (!id) return null

  const stop = () =>
    void stopRecording()
      .then(() => navigate(`/meetings/${id}`))
      .catch((err) => toast.error("Couldn't end the recording", { description: errorMessage(err) }))

  return (
    <div role="status" data-own-keys className="flex shrink-0 items-center gap-3 border-b border-danger/20 bg-danger/8 px-4 py-2 text-sm">
      <span className="size-2.5 shrink-0 animate-pulse rounded-full bg-danger" />
      <button type="button" className="font-medium text-fg hover:underline" onClick={() => navigate(`/meetings/${id}`)}>
        Recording a meeting
      </button>
      <span className="tabular-nums text-fg-muted">{clock(now - startedAt)}</span>
      <span className="flex-1" />
      <Level track="you" label="You" />
      {canHearOthers() && <Level track="others" label="Others" />}
      <Button size="xs" variant="danger" loading={stopping} onClick={stop}>
        <IconPlayerStopFilled size={13} /> Stop
      </Button>
    </div>
  )
}
