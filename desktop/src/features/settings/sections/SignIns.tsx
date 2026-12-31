/** Settings > Browser: the websites you signed in to in Sentient's browser, with Sign out (#111). */
import { IconLogout, IconWorldWww } from '@tabler/icons-react'
import { useState } from 'react'
import { toast } from 'sonner'
import { Button, ConfirmDialog, FormSection } from '@/components/ui'
import { useSignIns, useSignOut } from '@/features/browser/state'
import { errorMessage } from '@/lib/api'
import type { BrowserSignIn } from '@/lib/types'
import { relativeTime } from '@/lib/utils'

export function SignInsSection() {
  const { data } = useSignIns()
  const signOut = useSignOut()
  const [leaving, setLeaving] = useState<BrowserSignIn | null>(null)
  if (!data) return null
  const profiles = new Set(data.map((s) => s.profile)).size

  return (
    <FormSection title="Websites you signed in to" description="Sentient can use these as you, in its own browser. Sign out to take that away.">
      {data.length === 0 && <p className="px-4 py-3 text-sm text-fg-subtle">None yet. When a task needs you to sign in somewhere, the website shows up here.</p>}
      {data.map((s) => (
        <div key={`${s.profile} ${s.site}`} className="flex items-center gap-3 px-4 py-3">
          <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-accent/10 text-accent-text">
            <IconWorldWww size={16} />
          </span>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-medium text-fg">{s.site}</div>
            <div className="truncate text-xs text-fg-subtle">
              {s.at ? `Since ${relativeTime(s.at)}` : ''}
              {(profiles > 1 || s.profile !== 'default') && ` · profile ${s.profile}`}
            </div>
          </div>
          <Button size="xs" variant="ghost" leftIcon={<IconLogout size={13} />} loading={signOut.isPending && signOut.variables?.site === s.site && signOut.variables.profile === s.profile} onClick={() => setLeaving(s)}>
            Sign out
          </Button>
        </div>
      ))}
      <ConfirmDialog
        open={!!leaving}
        onOpenChange={(o) => !o && setLeaving(null)}
        title={`Sign out of ${leaving?.site ?? ''}?`}
        description="Sentient’s browser forgets this website: its cookies and everything it stored there. Tasks that use it will ask you to sign in again."
        confirmLabel="Sign out"
        onConfirm={async () => {
          if (!leaving) return
          try {
            await signOut.mutateAsync(leaving)
            toast.success(`Signed out of ${leaving.site}`)
          } catch (e) {
            toast.error('Couldn’t sign out', { description: errorMessage(e) })
          }
        }}
      />
    </FormSection>
  )
}
