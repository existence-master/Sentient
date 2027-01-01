/** Lets the user save text or a base64 file; the app asks where. */
export function saveFile(filename: string, content: { text?: string; zip?: string }) {
  const blob = content.zip
    ? new Blob([Uint8Array.from(atob(content.zip), (c) => c.charCodeAt(0))], { type: 'application/zip' })
    : new Blob([content.text ?? ''], { type: 'application/octet-stream' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}
