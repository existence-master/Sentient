import { IconExternalLink, IconEye, IconFile, IconFileSpreadsheet, IconFileText, IconFileTypePdf, IconPresentation, IconWorld } from '@tabler/icons-react'
import { api } from '@/lib/api'
import { fileBase, IMAGE_FILE_RE, openOutputFile, outputPath } from '../chat/files'
import { PREVIEW_RE, usePreview } from './preview'

const ICONS: Array<[RegExp, typeof IconFile]> = [
  [/\.(csv|xlsx?|xlsm|tsv)$/i, IconFileSpreadsheet],
  [/\.pptx?$/i, IconPresentation],
  [/\.pdf$/i, IconFileTypePdf],
  [/\.html?$/i, IconWorld],
  [/\.(docx?|md|txt)$/i, IconFileText]
]

/** A file Sentient made: press it to look at it. `name` is as the tool gave it; `path` skips `outputPath`'s guess. */
export function FileChip({ name, path }: { name: string; path?: string }) {
  const base = fileBase(name)
  const at = path ?? outputPath(name)
  const Icon = ICONS.find(([re]) => re.test(base))?.[1] ?? IconFile
  const previews = usePreview((s) => s.ready) && PREVIEW_RE.test(base)
  return (
    <button
      type="button"
      onClick={() => void openOutputFile(name, at)}
      title={`Open ${base}`}
      className="group flex h-11 max-w-64 items-center gap-2.5 rounded-lg border border-border bg-elevated/50 pl-1.5 pr-3 text-left transition-colors hover:border-border-strong hover:bg-elevated"
    >
      {IMAGE_FILE_RE.test(base) ? (
        <img src={api.files.contentUrl(at)} alt="" className="size-8 rounded-md border border-border object-cover" />
      ) : (
        <span className="flex size-8 items-center justify-center rounded-md bg-accent/10 text-accent-text">
          <Icon size={16} />
        </span>
      )}
      <span className="min-w-0">
        <span className="block truncate text-xs font-medium text-fg">{base}</span>
        <span className="flex items-center gap-1 text-2xs text-fg-subtle group-hover:text-accent-text">
          {previews ? <>Preview <IconEye size={11} /></> : <>Open <IconExternalLink size={10} /></>}
        </span>
      </span>
    </button>
  )
}
