/** Shown on every page while you have Sentient's browser (#111, #191): what to do there, and how to give it back. */
import { IconHandStop } from '@tabler/icons-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui'
import { errorMessage } from '@/lib/api'
import { useBrowserActions, useBrowserStatus } from './state'

export function YourTurnBar() {
  const hold = useBrowserStatus().data?.hold
  const { takeOver, handBack } = useBrowserActions()
  if (!hold) return null
  const onError = (e: unknown) => toast.error('That didn’t work', { description: errorMessage(e) })
  const give = (done: boolean) => handBack.mutate(done, { onError })
  return (
    <div role="status" data-own-keys className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-1.5 border-b border-warning/25 bg-warning/8 px-4 py-2 text-sm">
      <IconHandStop size={17} className="shrink-0 text-warning" />
      <div className="min-w-0 flex-1 basis-56">
        <span className="font-medium text-fg">{hold.asked && hold.why ? `Your turn: ${hold.why}` : 'You have the browser'}</span>{' '}
        <span className="text-fg-muted">
          {hold.asked ? 'Do it in the browser window that opened. Sentient goes on when you are done.' : 'Sentient waits until you hand it back.'}
        </span>
      </div>
      <Button size="xs" variant="ghost" onClick={() => takeOver.mutate(undefined, { onError })}>
        Show window
      </Button>
      {hold.asked && (
        <Button size="xs" variant="ghost" disabled={handBack.isPending} onClick={() => give(false)}>
          I can’t do this
        </Button>
      )}
      <Button size="xs" variant="primary" loading={handBack.isPending} onClick={() => give(true)}>
        {hold.asked ? 'Done, continue' : 'Hand back'}
      </Button>
    </div>
  )
}
