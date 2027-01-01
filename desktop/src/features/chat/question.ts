/** The form an app's question becomes (#579). Kept apart from the card so tests can load it in plain Node. */
import type { QuestionField } from '../../lib/types.ts'

export type FieldValue = string | boolean | string[]
export type FormValues = Record<string, FieldValue>

/** A moment as a date and time field wants it: this computer's own time, without a zone. '' when it isn't one. */
function localTime(value: string): string {
  const at = new Date(value)
  if (Number.isNaN(at.getTime())) return ''
  const two = (n: number): string => String(n).padStart(2, '0')
  const ms = at.getMilliseconds()
  const seconds = ms || at.getSeconds() ? `:${two(at.getSeconds())}${ms ? `.${String(ms).padStart(3, '0')}` : ''}` : ''
  return `${String(at.getFullYear()).padStart(4, '0')}-${two(at.getMonth() + 1)}-${two(at.getDate())}T${two(at.getHours())}:${two(at.getMinutes())}${seconds}`
}

export function startValues(fields: QuestionField[]): FormValues {
  const out: FormValues = {}
  for (const f of fields) {
    if (f.kind === 'boolean') out[f.name] = f.default === true
    else if (f.kind === 'choices') out[f.name] = Array.isArray(f.default) ? f.default : []
    else if (f.kind === 'choice' && f.required && f.options?.length === 1) out[f.name] = f.options[0].value
    else if (f.default === undefined) out[f.name] = ''
    else out[f.name] = f.format === 'date-time' ? localTime(String(f.default)) : String(f.default)
  }
  return out
}

/** What goes to the engine: numbers as numbers, empty fields left out. A number that isn't one stays as typed, so the
 *  engine can say which field is wrong. */
export function toAnswer(fields: QuestionField[], values: FormValues): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const f of fields) {
    const v = values[f.name]
    if (v === undefined || v === '') continue
    if ((f.kind === 'number' || f.kind === 'integer') && typeof v === 'string') {
      const n = Number(v)
      out[f.name] = Number.isFinite(n) ? n : v
    } else if (f.format === 'date-time' && typeof v === 'string') {
      const at = new Date(v)
      out[f.name] = Number.isNaN(at.getTime()) ? v : at.toISOString()
    } else out[f.name] = v
  }
  return out
}

/** True while something needed is still empty: the Send button waits for it. */
export function missing(fields: QuestionField[], values: FormValues): boolean {
  return fields.some((f) => {
    const v = values[f.name]
    return f.required && (v === undefined || v === '' || (Array.isArray(v) && !v.length))
  })
}
