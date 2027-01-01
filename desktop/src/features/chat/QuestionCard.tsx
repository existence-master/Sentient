/** What a connected app asks in the middle of a tool call (#579). The answer goes to that app, not to the model. */
import { IconCheck, IconClockX, IconMessageQuestion, IconX } from '@tabler/icons-react'
import { motion } from 'motion/react'
import { useId, useState } from 'react'
import { Button, Field, Input, Select, Switch, Textarea } from '@/components/ui'
import { api, errorMessage } from '@/lib/api'
import type { QuestionView } from '@/lib/chatFold'
import type { QuestionField } from '@/lib/types'
import { cn } from '@/lib/utils'
import { missing, startValues, toAnswer, type FieldValue } from './question'

/** What the dropdown's own "No answer" is called inside: no app's choice can be this. */
const NO_ANSWER = '\u0000'

export function QuestionCard({ question }: { question: QuestionView }) {
  const [values, setValues] = useState(() => startValues(question.fields))
  const [sending, setSending] = useState<'accept' | 'decline' | null>(null)
  const [error, setError] = useState('')
  const { server, fields } = question

  if (question.status !== 'waiting') {
    return (
      <div className="flex items-center gap-2 px-1 text-xs text-fg-subtle">
        {question.status === 'answered' ? (
          <>
            <IconCheck size={13} className="text-success" /> Your answer went to {server}.
          </>
        ) : question.status === 'declined' ? (
          <>
            <IconX size={13} className="text-warning" /> You didn’t answer {server}.
          </>
        ) : (
          <>
            <IconClockX size={13} className="text-fg-subtle" /> The question from {server} ended without an answer.
          </>
        )}
      </div>
    )
  }

  const send = (action: 'accept' | 'decline') => {
    setSending(action)
    setError('')
    api.questions
      .answer(question.questionId, action, action === 'accept' ? toAnswer(fields, values) : undefined)
      .catch((e) => {
        setError(errorMessage(e))
        setSending(null)
      })
  }

  return (
    <motion.form
      initial={{ opacity: 0, y: 4 }}
      animate={{ opacity: 1, y: 0 }}
      aria-label={`Question from ${server}`}
      onSubmit={(e) => {
        e.preventDefault()
        if (!sending && !missing(fields, values)) send('accept')
      }}
      className="overflow-hidden rounded-xl border border-accent/30 bg-accent/[0.05] shadow-soft"
    >
      <div className="flex items-start gap-3 px-4 pt-3.5">
        <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-accent/12 text-accent">
          <IconMessageQuestion size={17} />
        </div>
        <div className="min-w-0 flex-1" role="status">
          <div className="text-sm font-semibold text-fg">{server} asks you</div>
          <p className="selectable mt-0.5 whitespace-pre-wrap break-words text-sm text-fg-muted">{question.message}</p>
        </div>
      </div>
      <div className="space-y-3.5 px-4 pt-3.5 pl-15">
        {fields.map((f) => (
          <QuestionInput key={f.name} field={f} value={values[f.name]} disabled={!!sending} onChange={(v) => setValues((old) => ({ ...old, [f.name]: v }))} />
        ))}
        {error && <p className="text-xs text-danger" role="alert">{error}</p>}
      </div>
      <div className="flex flex-wrap items-center gap-2 px-4 py-3.5 pl-15">
        <Button type="submit" size="sm" variant="primary" loading={sending === 'accept'} disabled={!!sending || missing(fields, values)}>
          {fields.length ? 'Send answer' : 'Yes, go on'}
        </Button>
        <Button type="button" size="sm" variant="ghost" loading={sending === 'decline'} disabled={!!sending} onClick={() => send('decline')}>
          Don’t answer
        </Button>
        <span className="text-xs text-fg-subtle">Only {server} gets this. Never type a password here.</span>
      </div>
    </motion.form>
  )
}

function QuestionInput({ field, value, disabled, onChange }: { field: QuestionField; value: FieldValue | undefined; disabled: boolean; onChange: (v: FieldValue) => void }) {
  const id = useId()
  const few = (field.options?.length ?? 0) <= 6
  if (field.kind === 'boolean') {
    return (
      <div className="flex items-center gap-3">
        <Switch id={id} size="sm" checked={value === true} disabled={disabled} onCheckedChange={onChange} />
        <label htmlFor={id} className="text-sm text-fg">
          {field.label}
          {field.help && <span className="block text-xs text-fg-subtle">{field.help}</span>}
        </label>
      </div>
    )
  }
  const text = typeof value === 'string' ? value : ''
  const picked = Array.isArray(value) ? value : text ? [text] : []
  const many = field.kind === 'choices'
  return (
    <Field label={field.label} description={field.help || undefined} htmlFor={id} optional={!field.required}>
      {field.options && (many || few) ? (
        <div id={id} role={many ? 'group' : 'radiogroup'} aria-label={field.label} className="flex flex-wrap gap-2">
          {field.options.map((o) => {
            const on = picked.includes(o.value)
            return (
              <button
                key={o.value}
                type="button"
                role={many ? 'checkbox' : 'radio'}
                aria-checked={on}
                disabled={disabled}
                onClick={() => onChange(many ? (on ? picked.filter((v) => v !== o.value) : [...picked, o.value]) : on && !field.required ? '' : o.value)}
                className={cn(
                  'flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-sm transition-colors disabled:opacity-50',
                  on ? 'border-accent/60 bg-accent/12 text-fg' : 'border-border bg-field text-fg-muted hover:border-border-strong hover:text-fg'
                )}
              >
                {on && <IconCheck size={14} className="text-accent" />}
                {o.label}
              </button>
            )
          })}
        </div>
      ) : field.options ? (
        <Select
          id={id}
          value={text}
          onValueChange={(v) => onChange(v === NO_ANSWER ? '' : v)}
          disabled={disabled}
          placeholder="Choose…"
          options={[...(field.required || !text ? [] : [{ value: NO_ANSWER, label: 'No answer' }]), ...field.options.filter((o) => o.value)]}
          aria-label={field.label}
        />
      ) : field.kind === 'text' && !field.format && (field.max === undefined || field.max > 120) ? (
        <Textarea id={id} autoGrow rows={1} maxHeight={160} value={text} disabled={disabled} onChange={(e) => onChange(e.target.value)} />
      ) : (
        <Input
          id={id}
          type={field.kind !== 'text' ? 'number' : field.format === 'date' ? 'date' : field.format === 'date-time' ? 'datetime-local' : field.format === 'email' ? 'email' : field.format === 'uri' ? 'url' : 'text'}
          step={field.kind === 'number' || field.format === 'date-time' ? 'any' : undefined}
          min={field.kind !== 'text' ? field.min : undefined}
          max={field.kind !== 'text' ? field.max : undefined}
          value={text}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value)}
        />
      )}
    </Field>
  )
}
