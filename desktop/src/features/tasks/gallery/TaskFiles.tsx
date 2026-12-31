/** Task files (#184): save a task to pass it on, and open one after its safety check. */
import { IconDownload, IconFileImport, IconPlugConnected } from '@tabler/icons-react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useRef, useState } from 'react'
import { useNavigate } from 'react-router'
import { toast } from 'sonner'
import { Alert, Button, Dialog, Skeleton } from '@/components/ui'
import { SafetyReport } from '@/features/skills/SafetyReport'
import { qk } from '@/hooks/queryKeys'
import { upsertTask } from '@/hooks/tasks'
import { api, errorMessage } from '@/lib/api'
import { saveFile } from '@/lib/saveFile'
import type { TaskFileCheck } from '@/lib/types'
import { CONDITIONS, THENS, titleOf } from '../detail/scriptChoices'
import { describeSchedule } from '../schedule'
import { toolIdentity, useToolNames } from '../tools'

const MAX_BYTES = 256 * 1024

export function SaveTaskDialog({ taskId, open, onOpenChange }: { taskId: string; open: boolean; onOpenChange: (o: boolean) => void }) {
  const file = useQuery({ queryKey: qk.tasks.file(taskId), queryFn: () => api.tasks.file(taskId), enabled: open, staleTime: 0, gcTime: 0, retry: false })
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      size="lg"
      title="Save this task as a file"
      description="Anyone with Sentient can open it. Your results, notes and chats are not in it."
      footer={
        <>
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            leftIcon={<IconDownload size={15} />}
            disabled={!file.data}
            onClick={() => {
              if (!file.data) return
              saveFile(file.data.filename, file.data)
              onOpenChange(false)
            }}
          >
            Save file
          </Button>
        </>
      }
    >
      {file.isLoading ? (
        <Skeleton className="h-56 rounded-xl" />
      ) : file.isError ? (
        <Alert tone="danger" title="This task can't be saved as a file">
          {errorMessage(file.error)}
        </Alert>
      ) : file.data ? (
        <div className="space-y-2.5">
          <p className="text-sm text-fg-muted">This is everything in it. Look for names, addresses and links you don't want to pass on.</p>
          <pre tabIndex={0} className="max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-xl border border-border bg-surface px-3.5 py-3 font-mono text-xs leading-relaxed text-fg" aria-label="What is in the file">
            {file.data.text}
          </pre>
        </div>
      ) : null}
    </Dialog>
  )
}

export function OpenTaskDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const qc = useQueryClient()
  const navigate = useNavigate()
  const input = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<{ text: string; filename: string } | null>(null)
  const [accept, setAccept] = useState(false)
  const [over, setOver] = useState(false)
  const check = useMutation({ mutationFn: api.tasks.checkFile })
  const add = useMutation({
    mutationFn: api.tasks.addFile,
    onSuccess: (task) => {
      upsertTask(qc, task)
      close(false)
      navigate(`/tasks?task=${encodeURIComponent(task.task_id)}`)
    },
    onError: (e) => toast.error("Couldn't add the task", { description: errorMessage(e) })
  })
  const picked = useRef(0) // counts files: one that is still being read when another is chosen, or the window closed, is dropped
  const reset = () => {
    picked.current++
    setFile(null)
    setAccept(false)
    check.reset()
  }
  const close = (o: boolean) => {
    onOpenChange(o)
    if (!o) reset()
  }
  const read = async (f: File | undefined) => {
    if (!f) return
    reset()
    if (f.size > MAX_BYTES) return void toast.error('That file is too large to be a task')
    const mine = picked.current
    const text = await f.text().catch(() => null)
    if (mine !== picked.current) return
    if (text === null) return void toast.error("That file can't be read")
    const next = { text, filename: f.name }
    setFile(next)
    check.mutate(next)
  }
  const high = check.data?.vetting.verdict === 'high'

  return (
    <Dialog
      open={open}
      onOpenChange={close}
      size="lg"
      title={check.data ? 'Add this task?' : 'Open a task file'}
      description={check.data ? 'Nothing runs until you approve its plan.' : 'Sentient checks it first and shows you what it would do.'}
      footer={
        <>
          <Button variant="ghost" onClick={() => close(false)}>
            Cancel
          </Button>
          {check.data && (
            <Button variant="secondary" onClick={() => input.current?.click()}>
              Another file
            </Button>
          )}
          <Button
            variant={high ? 'danger' : 'primary'}
            disabled={!check.data || !file || (high && !accept)}
            loading={add.isPending}
            onClick={() => file && add.mutate({ ...file, ...(high ? { accept_risk: true } : {}) })}
          >
            {high ? 'Add anyway' : 'Add task'}
          </Button>
        </>
      }
    >
      <input
        ref={input}
        type="file"
        accept=".json"
        className="hidden"
        aria-label="Task file"
        onChange={(e) => {
          void read(e.target.files?.[0])
          e.target.value = ''
        }}
      />
      {check.data ? (
        <Checked data={check.data} accept={accept} onAccept={setAccept} />
      ) : (
        <div className="space-y-3">
          <button
            type="button"
            onClick={() => input.current?.click()}
            onDragOver={(e) => {
              e.preventDefault()
              setOver(true)
            }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => {
              e.preventDefault()
              setOver(false)
              void read(e.dataTransfer.files[0])
            }}
            className={`flex w-full flex-col items-center gap-2 rounded-xl border border-dashed px-4 py-10 text-sm transition-colors ${over ? 'border-accent bg-accent/[0.06] text-fg' : 'border-border-strong text-fg-muted hover:bg-hover hover:text-fg'}`}
          >
            <IconFileImport size={22} />
            {check.isPending ? 'Checking the file…' : 'Choose a file, or drop it here'}
          </button>
          {check.isError && (
            <Alert tone="danger" title={`Can't open ${file?.filename ?? 'this file'}`}>
              {errorMessage(check.error)}
            </Alert>
          )}
        </div>
      )}
    </Dialog>
  )
}

function Checked({ data, accept, onAccept }: { data: TaskFileCheck; accept: boolean; onAccept: (v: boolean) => void }) {
  const { task, vetting, apps } = data
  const { names } = useToolNames()
  const schedule = describeSchedule(task.schedule)
  const missing = apps.filter((a) => !a.connected)
  return (
    <div className="max-h-[62vh] space-y-3.5 overflow-y-auto pr-1">
      <SafetyReport vetting={vetting} countFiles={false} />
      <div className="rounded-xl border border-border bg-surface px-4 py-3">
        <div className="text-sm font-medium text-fg">{task.name}</div>
        <div className="mt-0.5 text-xs text-fg-subtle">
          {schedule.text}
          {schedule.detail && ` · matching ${schedule.detail}`}
        </div>
        <p className="mt-2 whitespace-pre-wrap break-words text-sm text-fg-muted">{task.description}</p>
        {task.plan.length > 0 && (
          <ol className="mt-3 list-decimal space-y-1 pl-5 text-sm text-fg">
            {task.plan.map((s, i) => (
              <li key={i} className="break-words">
                {s.tool && <span className="text-fg-subtle">{toolIdentity(s.tool, names).label}{s.description && ' · '}</span>}
                {s.description}
              </li>
            ))}
          </ol>
        )}
        {task.script && (
          <p className="mt-3 text-sm text-fg">
            {titleOf(CONDITIONS, task.script.condition)}. Then: {titleOf(THENS, task.script.then).toLowerCase()}.
          </p>
        )}
        {task.script && (
          <pre tabIndex={0} aria-label="Check script" className="mt-1.5 max-h-56 overflow-auto rounded-lg border border-border bg-elevated px-3 py-2 font-mono text-xs text-fg">
            {task.script.code}
          </pre>
        )}
      </div>
      {missing.length > 0 && (
        <p className="flex items-start gap-1.5 text-xs text-fg-muted">
          <IconPlugConnected size={14} className="mt-px shrink-0" />
          <span>
            {missing.map((a) => a.name).join(', ')} {missing.length > 1 ? "aren't" : "isn't"} connected here. The task needs {missing.length > 1 ? 'them' : 'it'} to work.
          </span>
        </p>
      )}
      {vetting.verdict === 'high' && (
        <label className="flex items-start gap-2 text-sm text-fg">
          <input type="checkbox" checked={accept} onChange={(e) => onAccept(e.target.checked)} className="mt-0.5 size-4 shrink-0 cursor-pointer accent-danger" />
          <span>I read what was found and trust where this file came from.</span>
        </label>
      )}
    </div>
  )
}
