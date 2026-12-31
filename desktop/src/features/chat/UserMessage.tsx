import { IconArrowBackUp, IconCheck, IconCopy, IconFile, IconFileOff, IconPhoto, IconPhotoOff, IconPlayerStop } from '@tabler/icons-react'
import { memo, useState } from 'react'
import { Button, IconButton } from '@/components/ui'
import { useFileExists } from '@/hooks/core'
import { api } from '@/lib/api'
import type { AttachmentView, UserMessageView } from '@/lib/chatFold'
import { cn, copyText, formatBytes } from '@/lib/utils'

const IMAGE_RE = /\.(png|jpe?g|gif|webp|bmp|svg)$/i

export function isImageAttachment(a: AttachmentView): boolean {
  return (a.mime ?? '').startsWith('image/') || IMAGE_RE.test(a.name)
}

export function AttachmentChip({ a, className }: { a: AttachmentView; className?: string }) {
  const image = isImageAttachment(a)
  const src = a.previewUrl ?? (image ? api.files.contentUrl(a.name) : undefined)
  const base = a.name.split('/').pop() ?? a.name
  // an attachment from the chat's history can be gone (deleted, or it went with an incognito chat): say so (#458)
  const [failed, setFailed] = useState(false)
  const exists = useFileExists(a.name, !!a.saved && (!image || failed))
  if (exists.data === false) {
    return (
      <div
        className={cn('flex h-11 max-w-60 items-center gap-2.5 rounded-xl border border-dashed border-border px-3', className)}
        title={base}
      >
        <div className="flex size-7 shrink-0 items-center justify-center rounded-md bg-sunken text-fg-subtle">
          {image ? <IconPhotoOff size={15} /> : <IconFileOff size={15} />}
        </div>
        <div className="min-w-0">
          <div className="truncate text-xs font-medium text-fg-muted">{base}</div>
          <div className="text-2xs text-fg-subtle">No longer available</div>
        </div>
      </div>
    )
  }
  if (image && src && !failed) {
    return (
      <div className={cn('overflow-hidden rounded-xl border border-border bg-sunken', className)} title={base}>
        <img src={src} alt={base} className="h-28 max-w-56 object-cover" onError={() => setFailed(true)} />
      </div>
    )
  }
  return (
    <div className={cn('flex h-11 max-w-60 items-center gap-2.5 rounded-xl border border-border bg-surface px-3', className)} title={base}>
      <div className="flex size-7 shrink-0 items-center justify-center rounded-md bg-accent/10 text-accent-text">
        {image ? <IconPhoto size={15} /> : <IconFile size={15} />}
      </div>
      <div className="min-w-0">
        <div className="truncate text-xs font-medium text-fg">{base}</div>
        {a.size !== undefined && <div className="text-2xs text-fg-subtle">{formatBytes(a.size)}</div>}
      </div>
    </div>
  )
}

export interface UserMessageProps {
  message: UserMessageView
  onRestore?: (text: string) => void
  /** Take this message and everything after it out of the chat, to say it differently (#188). */
  onGoBack?: (messageId: string) => void
}

export const UserMessage = memo(function UserMessage({ message, onRestore, onGoBack }: UserMessageProps) {
  const [copied, setCopied] = useState(false)
  return (
    <div data-message-id={message.id} className={cn('group/user flex flex-col items-end gap-1.5 rounded-xl transition-shadow', message.pending && 'opacity-80')}>
      {message.attachments.length > 0 && (
        <div className="flex max-w-[85%] flex-wrap justify-end gap-1.5">
          {message.attachments.map((a) => (
            <AttachmentChip key={a.name} a={a} />
          ))}
        </div>
      )}
      {message.notSent && (
        <div className="flex items-center gap-1 text-2xs text-fg-subtle">
          <IconPlayerStop size={11} />
          Stopped. Your queued message wasn't sent.
        </div>
      )}
      {message.text.trim() && (
        <div
          className={cn(
            'selectable max-w-[85%] whitespace-pre-wrap break-words rounded-2xl rounded-br-md border px-4 py-2.5 text-md leading-relaxed',
            message.notSent ? 'border-dashed border-border-strong text-fg-subtle' : 'border-border bg-elevated text-fg shadow-soft'
          )}
        >
          {message.text}
        </div>
      )}
      {message.notSent && onRestore && message.text.trim() && (
        <Button size="xs" variant="ghost" onClick={() => onRestore(message.text)}>
          Put it back in the message box
        </Button>
      )}
      <div className="flex h-6 items-center opacity-0 transition-opacity focus-within:opacity-100 group-hover/user:opacity-100">
        {onGoBack && <IconButton size="xs" label="Go back to here and change it" icon={<IconArrowBackUp size={14} />} onClick={() => onGoBack(message.id)} />}
        <IconButton
          size="xs"
          label={copied ? 'Copied' : 'Copy'}
          icon={copied ? <IconCheck size={13} /> : <IconCopy size={13} />}
          onClick={async () => {
            if (await copyText(message.text)) {
              setCopied(true)
              setTimeout(() => setCopied(false), 1400)
            }
          }}
        />
      </div>
    </div>
  )
})
