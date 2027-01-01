/** The form an app's question becomes (#579). Kept apart from the card so tests can load it in plain Node. */
import type { QuestionField } from '../../lib/types.ts'

export type FieldValue = string | boolean | string[]
export type FormValues = Record<string, FieldValue>

export function startValues(fields: QuestionField[]): FormValues {
  const out: FormValues = {}
  for (const f of fields) {
    if (f.kind === 'boolean') out[f.name] = f.default === true
    else if (f.kind === 'choices') out[f.name] = Array.isArray(f.default) ? f.default : []
    else if (f.kind === 'choice' && f.required && f.options?.length === 1) out[f.name] = f.options[0].value
    else out[f.name] = f.default === undefined ? '' : String(f.default)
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
