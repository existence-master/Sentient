/** When a check script tells the user something, and what happens then. */
import { IconArrowsDiff, IconBell, IconBellRinging, IconRepeat, IconRocket, IconSparkles, type Icon } from '@tabler/icons-react'
import type { ScriptCondition, ScriptThen } from '@/lib/types'

export interface Choice<T extends string> {
  value: T
  title: string
  body: string
  icon: Icon
}

export const CONDITIONS: Array<Choice<ScriptCondition>> = [
  { value: 'noteworthy', title: 'Tell me when something important changes', body: 'Each check is compared with the one before. When something changed, AI decides if it matters.', icon: IconSparkles },
  { value: 'changed', title: 'Tell me when anything changes', body: 'Each check is compared with the one before.', icon: IconArrowsDiff },
  { value: 'alert', title: 'Tell me when the script raises an alert', body: 'The script decides, for example when a price drops below your target.', icon: IconBellRinging },
  { value: 'every_run', title: 'Report every run', body: 'You hear about each check that prints something, even if it is the same as last time.', icon: IconRepeat }
]

export const THENS: Array<Choice<ScriptThen>> = [
  { value: 'notify', title: 'Just notify me', body: 'You get a notification with what it found.', icon: IconBell },
  { value: 'run', title: 'Run the task', body: 'Sentient picks it up from there and follows the plan.', icon: IconRocket }
]

export function titleOf<T extends string>(choices: Array<Choice<T>>, value: T): string {
  return choices.find((c) => c.value === value)?.title ?? value
}
