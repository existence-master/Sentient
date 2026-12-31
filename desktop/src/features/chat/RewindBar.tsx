import { IconArrowBackUp } from '@tabler/icons-react'
import { Button } from '@/components/ui'
import { useRewound } from './rewound'
import { stayedDone } from './useBranch'

/** Above the message box after the user went back to a message, until they send something (#188). */
export function RewindBar({ sessionId, busy, waiting, onUndo }: { sessionId: string; busy: boolean; waiting: boolean; onUndo: () => void }) {
  const last = useRewound((s) => s.chats[sessionId]?.at(-1))
  if (!last) return null
  return (
    <div role="status" className="mb-2 flex items-start gap-2.5 rounded-xl border border-border-strong bg-elevated px-3.5 py-2.5 text-xs text-fg-muted">
      <IconArrowBackUp size={16} className="mt-px shrink-0" aria-hidden />
      <p className="min-w-0 flex-1 leading-relaxed">
        <span className="font-medium text-fg">You went back to this message.</span> What came after it is out of the chat. {stayedDone(last.done)}
      </p>
      <Button size="xs" variant="secondary" className="shrink-0" loading={busy} disabled={waiting} onClick={onUndo}>
        Undo
      </Button>
    </div>
  )
}
