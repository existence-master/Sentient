/** Fills in the blanks of a ready task ("Check {link} every {hours} hours"). */
import type { TaskTemplate } from '../../../lib/types.ts'

export type PromptPart = { text: string } | { blank: string }

export function promptParts(prompt: string): PromptPart[] {
  return prompt
    .split(/(\{[a-z_]+\})/)
    .filter(Boolean)
    .map((p) => (/^\{[a-z_]+\}$/.test(p) ? { blank: p.slice(1, -1) } : { text: p }))
}

export const startValues = (t: TaskTemplate): Record<string, string> => Object.fromEntries(t.blanks.map((b) => [b.id, b.value ?? '']))

/** What was typed goes in as it is, also when it holds a `{word}` of its own. */
export const fillPrompt = (prompt: string, values: Record<string, string>): string =>
  promptParts(prompt)
    .map((p) => ('blank' in p ? (values[p.blank] ?? '').trim() : p.text))
    .join('')

export const missingBlanks = (t: TaskTemplate, values: Record<string, string>): string[] =>
  t.blanks.filter((b) => !values[b.id]?.trim()).map((b) => b.id)

/** The gallery's sections in their own order. */
export function byCategory(items: TaskTemplate[]): Array<[string, TaskTemplate[]]> {
  const out = new Map<string, TaskTemplate[]>()
  for (const t of items) out.set(t.category, [...(out.get(t.category) ?? []), t])
  return [...out]
}
