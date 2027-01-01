/** What the helper screens say about a goal split between helpers (#109). Kept apart so tests can load it in plain Node. */
import type { Subagent } from '../../lib/types.ts'

type Helper = Pick<Subagent, 'subagent_id' | 'parent_call_id' | 'status'>

/** How far a coordinator is, from the helpers it started. */
export function coordinatorProgress(parts: number, helpers: Helper[]): string {
  const ended = helpers.filter((h) => h.status !== 'running').length
  return parts > 0 && ended >= parts ? 'Putting the results together' : `${ended} of ${parts} parts done`
}

/** How many are at work: a coordinator counts as the helpers it has running, not as one more. */
export function helpersWorking(running: Helper[], all: Helper[]): number {
  return running.reduce((n, s) => n + Math.max(1, all.filter((h) => h.parent_call_id === s.subagent_id && h.status === 'running').length), 0)
}
