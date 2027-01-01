/** A trigger's filter in words, with its groups kept: `(subject is A or subject is B) and recipient is Maya`. */
type Condition = Record<string, unknown>

/** What a condition that can never be true matches, such as an empty `$or`. */
export const NOTHING = 'nothing'

/** `{subject: {}}` asks nothing of the subject, so it is always true. */
const isEmpty = (v: unknown) => !!v && typeof v === 'object' && !Array.isArray(v) && !Object.keys(v).length

/** `leaf` says one field's condition. Reads a filter as the engine does (`event_matches_filter` in tasks/triggers.py). */
export function filterText(filter: Condition, leaf: (field: string, condition: unknown) => string): string {
  const read = (cond: unknown): { text: string; parts: number } => {
    if (!cond || typeof cond !== 'object' || Array.isArray(cond)) return { text: NOTHING, parts: 1 }
    const all = Object.entries(cond as Condition).map(([key, sub]) => {
      if (key === '$not') return { text: `not (${read(sub).text})`, parts: 1 }
      if (key !== '$or' && key !== '$and') return { text: isEmpty(sub) ? 'anything' : leaf(key, sub), parts: 1 }
      if (!Array.isArray(sub) || (!sub.length && key === '$or')) return { text: NOTHING, parts: 1 }
      if (!sub.length) return { text: 'anything', parts: 1 }
      return join(sub.map(read), key === '$or' ? ' or ' : ' and ')
    })
    return all.length ? join(all, ' and ') : { text: 'anything', parts: 1 }
  }
  const join = (parts: Array<{ text: string; parts: number }>, word: string) =>
    parts.length === 1 ? parts[0] : { text: parts.map((p) => (p.parts > 1 ? `(${p.text})` : p.text)).join(word), parts: parts.length }
  return read(filter).text
}
