/** Until when suggestions and tasks may act on a memory (#651). No imports, so its test runs in plain Node. */

export function isOver(memory: { act_until?: string | null }, now = Date.now()): boolean {
  return !!memory.act_until && new Date(memory.act_until).getTime() <= now
}

/** For `<input type="datetime-local">`, in this computer's time. */
export function toLocalInput(iso: string | null | undefined): string {
  const d = iso ? new Date(iso) : null
  if (!d || Number.isNaN(d.getTime())) return ''
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`
}
