import type { VoiceAudioMetrics } from '@/lib/types'

const seconds = (ms: number): string => `${(ms / 1000).toFixed(1)} s`

/** From the user's last word to Sentient's first, and where that time went. Null when nothing was spoken. */
export function answerTime(m: VoiceAudioMetrics | undefined): { label: string; detail: string } | null {
  if (m?.first_audio_ms == null) return null
  const wait = m.wait_ms ?? 0
  const heard = m.stt_ms ?? 0
  const voice = m.first_tts_ms ?? 0
  const parts = [
    wait && `waiting for you to finish ${seconds(wait)}`,
    heard && `understanding you ${seconds(heard)}`,
    `thinking ${seconds(Math.max(0, m.first_audio_ms - heard - voice))}`,
    voice && `getting the voice ready ${seconds(voice)}`
  ].filter(Boolean)
  return { label: `answered in ${seconds(wait + m.first_audio_ms)}`, detail: parts.join(', ').replace(/^./, (c) => c.toUpperCase()) }
}
