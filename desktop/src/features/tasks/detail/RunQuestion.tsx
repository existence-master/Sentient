/** A question a running task asked (`ask_user`, a limit, or being stuck): pick an option or type an answer. */
import { IconAlertTriangle, IconHandStop, IconMessageQuestion, IconSend, IconShieldQuestion, IconWorldWww } from '@tabler/icons-react'
import { useState } from 'react'
import { toast } from 'sonner'
import { Button, Textarea } from '@/components/ui'
import { useBrowserActions } from '@/features/browser/state'
import { ActionPreview } from '@/features/chat/ActionPreview'
import { errorMessage } from '@/lib/api'
import type { Run, Task } from '@/lib/types'
import { cn, relativeTime } from '@/lib/utils'
import { useTaskOps } from '../useTaskOps'

export function RunQuestion({ task, run, className }: { task: Task; run: Run; className?: string }) {
  const ops = useTaskOps()
  const { takeOver } = useBrowserActions()
  const [text, setText] = useState('')
  const [picked, setPicked] = useState<string | null>(null)
  const q = run.pending_question
  if (!q?.question) return null
  const id = task.task_id
  const stuck = q.kind === 'stuck'
  const approval = q.kind === 'approval' // a call held until you allow it (#139)
  const typed = !approval || q.options.length === 0 // approvals answer with their buttons; typing only without them
  const sending = ops.isBusy('answerQuestion', id)
  const send = (answer: string) => {
    const a = answer.trim()
    if (!a || sending) return
    setPicked(a)
    void ops.answerQuestion(id, run.run_id, a).then((res) => {
      if (res) setText('')
      else setPicked(null)
    })
  }

  return (
    <form
      className={cn('overflow-hidden rounded-xl border border-warning/30 bg-warning/5', className)}
      onSubmit={(e) => {
        e.preventDefault()
        send(text)
      }}
    >
      <div className="flex items-start gap-3 border-b border-warning/20 px-4 py-3">
        <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-warning/15 text-warning">
          {q.page ? <IconHandStop size={17} /> : stuck ? <IconAlertTriangle size={17} /> : approval ? <IconShieldQuestion size={17} /> : <IconMessageQuestion size={17} />}
        </span>
        <div className="min-w-0">
          <div className="text-sm font-semibold text-fg">
            {q.page ? 'Sentient needs you in the browser' : stuck ? 'Sentient is stuck' : approval ? 'Sentient needs your OK to carry on' : 'Sentient needs your answer to carry on'}
          </div>
          <div className="text-xs text-fg-muted">
            The task is paused{q.asked_at ? ` since ${relativeTime(q.asked_at)}` : ''}.{' '}
            {q.page
              ? 'Do the step in the browser window. The task goes on when you hand the browser back or press Continue.'
              : stuck
              ? 'Try again once you have helped, skip this step, cancel, or tell it what to do.'
              : approval
                ? `Choose how far your OK goes.${q.expires_at ? ` It stops on its own ${relativeTime(q.expires_at)} if nobody answers.` : ''}`
                : 'Your answer picks it up right where it stopped.'}
          </div>
        </div>
      </div>
      <div className="space-y-3 px-4 py-4">
        <p className="whitespace-pre-wrap text-sm font-medium text-fg">{q.question}</p>
        {approval && q.preview && <ActionPreview preview={q.preview} />}
        {q.options.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {q.page && (
              <Button
                type="button"
                size="sm"
                variant="primary"
                leftIcon={<IconWorldWww size={14} />}
                loading={takeOver.isPending}
                onClick={() => takeOver.mutate({ task_id: id, run_id: run.run_id }, { onError: (e) => toast.error("Couldn't open the browser", { description: errorMessage(e) }) })}
              >
                Open browser
              </Button>
            )}
            {q.options.map((o) => (
              <Button key={o} type="button" size="sm" variant="secondary" loading={sending && picked === o} disabled={sending} onClick={() => send(o)}>
                {o}
              </Button>
            ))}
          </div>
        )}
        {typed && (
          <Textarea
          autoGrow
          rows={1}
          minHeight={38}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              send(text)
            }
          }}
          placeholder={q.options.length ? 'Or type your own answer' : 'Your answer'}
          aria-label="Your answer"
          className="bg-surface"
          />
        )}
      </div>
      <div className="flex items-center gap-3 border-t border-warning/20 px-4 py-2.5">
        <span className="text-xs text-fg-subtle">
          {approval
            ? 'When you are away from Sentient, this also goes to your paired Telegram, Discord or WhatsApp chat.'
            : 'You can also answer from the notification or a paired Telegram or Discord chat.'}
        </span>
        <span className="flex-1" />
        {typed && (
        <Button type="submit" size="sm" variant="primary" leftIcon={<IconSend size={14} />} disabled={!text.trim() || sending} loading={sending && picked === text.trim()}>
          Send answer
        </Button>
        )}
      </div>
    </form>
  )
}
