/**
 * "Connect Google Calendar?" under a reply that needed an app which isn't connected (docs/API.md section 2, #668).
 * The engine picks the app; the connect screen opens right here, and the question can be asked again afterwards.
 */
import { IconCircleCheckFilled, IconPlugConnected, IconRefresh } from '@tabler/icons-react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { motion } from 'motion/react'
import { useState } from 'react'
import { toast } from 'sonner'
import { Button } from '@/components/ui'
import { BrandIcon } from '@/features/integrations/BrandIcon'
import { ConnectDialog } from '@/features/integrations/ConnectDialog'
import { useIntegrations } from '@/hooks/integrations'
import { qk } from '@/hooks/queryKeys'
import { api, errorMessage } from '@/lib/api'
import type { ConnectOffer } from '@/lib/types'

/** `rowId` is the transcript row the engine left for the offer: a later one asks again. */
export function ConnectOfferCard({ sessionId, rowId, onAskAgain }: { sessionId: string; rowId: string; onAskAgain?: () => void }) {
  const qc = useQueryClient()
  const key = qk.connectOffer(sessionId, rowId)
  const offer = useQuery({ queryKey: key, queryFn: () => api.connectOffer.get(sessionId), retry: false })
  const integrations = useIntegrations()
  const [connecting, setConnecting] = useState<string | null>(null)
  const never = useMutation({
    mutationFn: (apps: ConnectOffer[]) => Promise.all(apps.map((a) => api.connectOffer.never(a.id))),
    onSuccess: (_, apps) => {
      qc.setQueryData<ConnectOffer[]>(key, [])
      toast.success(`Chats won't offer ${apps.map((a) => a.display_name).join(' or ')} again`, {
        description: 'You can still connect it under Integrations.'
      })
    },
    onError: (err) => toast.error("Couldn't save that", { description: errorMessage(err) })
  })

  const apps = offer.data ?? []
  if (!apps.length) return null
  const live = (id: string) => integrations.data?.find((i) => i.id === id)
  const ready = apps.filter((a) => live(a.id)?.connected ?? a.connected)
  const connected = ready[0]
  // one of two email apps is enough, but a calendar doesn't help with the email the message also asked about
  const missing = apps.filter((a) => !ready.some((r) => r.need === a.need))

  return (
    <motion.section
      aria-label={connected ? `${connected.display_name} is connected` : 'Connect an app'}
      initial={{ opacity: 0, y: 4 }}
      animate={{ opacity: 1, y: 0 }}
      className="rounded-xl border border-border-strong bg-elevated px-4 py-3.5 shadow-soft"
    >
      <div className="flex items-start gap-3">
        <BrandIcon id={(connected ?? apps[0]).id} icon={(connected ?? apps[0]).icon} size={34} />
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5 text-sm font-semibold text-fg">
            {connected ? (
              <>
                <IconCircleCheckFilled size={16} className="text-success" aria-hidden /> {connected.display_name} is connected
              </>
            ) : apps.length === 1 ? (
              `Connect ${apps[0].display_name}?`
            ) : new Set(apps.map((a) => a.need)).size === 1 ? (
              'Connect one of these?'
            ) : (
              'Connect these apps?'
            )}
          </div>
          <p className="mt-0.5 text-sm text-fg-muted">
            {connected ? 'Ask again, and Sentient can use it.' : 'Then Sentient can help with this here and in every other chat.'}
          </p>
        </div>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        {connected && onAskAgain && (
          <Button size="sm" variant="primary" leftIcon={<IconRefresh size={14} />} onClick={onAskAgain}>
            Ask again
          </Button>
        )}
        {missing.map((a, i) => (
          <Button
            key={a.id}
            size="sm"
            variant={i === 0 && !connected ? 'primary' : 'secondary'}
            leftIcon={<IconPlugConnected size={14} />}
            disabled={!live(a.id)}
            onClick={() => setConnecting(a.id)}
          >
            Connect {a.display_name}
          </Button>
        ))}
        {!connected && (
          <Button size="sm" variant="ghost" loading={never.isPending} onClick={() => never.mutate(apps)}>
            Don't offer this again
          </Button>
        )}
      </div>
      <ConnectDialog
        integration={(connecting && live(connecting)) || null}
        open={!!connecting}
        onOpenChange={(o) => !o && setConnecting(null)}
      />
    </motion.section>
  )
}
