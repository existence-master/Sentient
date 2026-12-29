/** The speech pack (#605): one download that lets the installed app listen and speak on this computer. */
import { IconDownload, IconEar, IconEarOff, IconPlayerStop, IconTrash } from '@tabler/icons-react'
import { type ReactNode, useState } from 'react'
import { toast } from 'sonner'
import { Button, Card, ConfirmDialog, ProgressBar } from '@/components/ui'
import { useSpeechPack, useSpeechPackActions, useVoiceStatus } from '@/hooks/voice'
import { errorMessage } from '@/lib/api'
import type { SpeechPackStatus } from '@/lib/types'
import { cn, formatBytes } from '@/lib/utils'

/** True when nothing on this computer can turn speech into text yet. False from source, which needs no pack. */
export function needsSpeechPack(pack: SpeechPackStatus | undefined): boolean {
  return !!pack && pack.state !== 'not_needed' && pack.state !== 'installed'
}

const CLOUD: Record<string, string> = { openai: 'OpenAI', deepgram: 'Deepgram', elevenlabs: 'ElevenLabs' }

/** `setup` is the shorter offer in the setup flow: it disappears when there is nothing to offer. */
export function SpeechPackCard({ setup = false, className }: { setup?: boolean; className?: string }) {
  const { data: pack } = useSpeechPack()
  const voice = useVoiceStatus()
  const { download, cancel, remove } = useSpeechPackActions()
  const [confirm, setConfirm] = useState(false)
  const [asked, setAsked] = useState({ left: false, bytes: 0 }) // what the question says, also while it is removing
  if (!pack || pack.state === 'not_needed' || (setup && pack.state === 'unavailable')) return null

  const failed = (title: string) => (e: unknown) => {
    toast.error(title, { description: errorMessage(e) })
  }
  const size = formatBytes(pack.size)
  const started = (pack.downloaded ?? 0) > 0
  // models of an older pack, or files that were in use when it was removed
  const left = pack.state === 'absent' && !setup && (pack.disk ?? 0) > 0
  const ask = () => {
    setAsked({ left, bytes: (pack.disk ?? 0) + (left ? (pack.downloaded ?? 0) : 0) })
    setConfirm(true)
  }
  const cloud = CLOUD[voice.data?.stt.provider ?? '']

  let title: ReactNode = 'Listen and speak on this computer'
  let text: ReactNode
  let actions: ReactNode = null
  let progress: number | null | undefined

  switch (pack.state) {
    case 'unavailable':
      title = "Sentient can't listen on this computer"
      text = `${pack.reason ?? ''} Dictation, push to talk and the wake word don't work here. For voice chats you can choose a cloud speech service below; what you say is then sent to it. Reading replies aloud works.`
      break
    case 'downloading':
      title = 'Downloading the speech pack'
      progress = pack.size ? (pack.downloaded ?? 0) / pack.size : null
      text = `${formatBytes(pack.downloaded)} of ${size}. You can keep using Sentient.`
      actions = (
        <Button size="sm" leftIcon={<IconPlayerStop size={13} />} loading={cancel.isPending} onClick={() => cancel.mutate(undefined, { onError: failed("Couldn't stop the download") })}>
          Stop
        </Button>
      )
      break
    case 'installing':
      title = 'Setting up the speech pack'
      progress = null
      text = 'Checked and unpacking. This takes a moment.'
      break
    case 'removing':
      title = 'Removing the speech pack'
      progress = null
      break
    case 'installed':
      title = 'Speech pack installed'
      text = cloud
        ? `Dictation, push to talk and the wake word work on this computer. Voice chats still use ${cloud}; pick Local under Speech recognition below to keep them here too.`
        : 'Sentient turns your voice into text on this computer, also without internet.'
      if (!setup) {
        text = `${text as string} It uses ${formatBytes(pack.disk)} on your disk.`
        actions = (
          <Button size="sm" variant="ghost" leftIcon={<IconTrash size={13} />} loading={remove.isPending} onClick={ask}>
            Remove
          </Button>
        )
      }
      break
    default:
      if (pack.update) {
        title = 'Get the speech pack for this version'
        text = `Sentient was updated, and the old speech pack doesn't fit any more, so it was removed. The new one is ${size} to download.`
      } else {
        text = `Download the speech pack and Sentient can turn your voice into text right here${cloud ? '' : ': nothing you say is sent to a cloud service'}. It is ${size} to download and takes about ${formatBytes(pack.unpacked)} on your disk.`
      }
      if (started) text = `${formatBytes(pack.downloaded)} of ${size} is already here. Continue whenever you like.`
      actions = (
        <div className="flex shrink-0 items-center gap-2">
          {(started || left) && (
            <Button size="sm" variant="ghost" loading={remove.isPending} onClick={() => left ? ask() : remove.mutate(undefined, { onError: failed("Couldn't delete the download") })}>
              Delete
            </Button>
          )}
          <Button
            size="sm"
            variant={setup ? undefined : 'primary'}
            leftIcon={<IconDownload size={13} />}
            loading={download.isPending}
            onClick={() => download.mutate(undefined, { onError: failed("Couldn't start the download") })}
          >
            {started ? 'Continue' : `Download ${size}`}
          </Button>
        </div>
      )
  }

  return (
    <Card
      className={cn('px-4 py-3.5', setup && 'bg-surface/70', className)}
      data-testid="speech-pack"
      onKeyDown={(e) => {
        if (setup && e.key === 'Enter') e.stopPropagation() // presses this card's button, not "Finish setup"
      }}
    >
      <span role="status" className="sr-only">
        {title}. {pack.error}
      </span>
      <div className="flex items-start gap-3">
        <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-accent/10 text-accent-text">
          {pack.state === 'unavailable' ? <IconEarOff size={18} /> : <IconEar size={18} />}
        </span>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-medium text-fg">{title}</div>
          {text && <div className="mt-0.5 text-xs leading-relaxed text-fg-subtle">{text}</div>}
          {!setup && pack.state === 'absent' && !started && (
            <div className="mt-1 text-xs leading-relaxed text-fg-subtle">
              {cloud
                ? `Until then, voice chats use ${cloud}, as you chose. Dictation, push to talk and the wake word need the pack.`
                : 'Until then, Sentient can read replies aloud but not listen. It never switches to a cloud service on its own.'}
            </div>
          )}
          {left && (
            <div className="mt-1 text-xs leading-relaxed text-fg-subtle">
              {formatBytes(pack.disk)} of voices, speech models or other files of the speech pack are still on your disk.
            </div>
          )}
          {pack.error && <div className="mt-1 text-xs text-danger">{pack.error}</div>}
        </div>
        {actions}
      </div>
      {progress !== undefined && <ProgressBar className="mt-3" value={progress} />}
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title={asked.left ? 'Delete what is left of the speech pack?' : 'Remove the speech pack?'}
        description={`This frees ${formatBytes(asked.bytes)}, including voices and speech models you downloaded for it. ${asked.left ? 'They are downloaded again if you need them later.' : "Sentient can't listen on this computer until you download it again."}`}
        confirmLabel={asked.left ? 'Delete' : 'Remove'}
        onConfirm={async () => {
          await remove.mutateAsync().catch(failed("Couldn't remove the speech pack"))
        }}
      />
    </Card>
  )
}
