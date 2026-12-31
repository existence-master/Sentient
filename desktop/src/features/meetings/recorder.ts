/**
 * Recording a meeting (#160): the microphone and the sound this computer plays, as two streams to the engine.
 *
 * It lives outside React, so moving between pages doesn't stop it. Nothing is kept here: a piece of sound is forgotten
 * once the engine has it. The engine decides whether a meeting is recorded; when it says no (Turn off in the title bar,
 * Stop everything), both streams end here too.
 */
import { create } from 'zustand'
import { type MicCapture, startMic, streamPcm, TARGET_RATE } from '@/features/voice/audio/capture'
import { api, ApiError } from '@/lib/api'
import { getBridge } from '@/lib/bridge'
import type { MeetingTrack } from '@/lib/types'

const PIECE_BYTES = TARGET_RATE * 2 * 5 // 5 seconds
/** Sound waiting for an engine that doesn't answer: the engine ends the meeting after 45 s anyway. */
const MAX_WAITING = 12

/** The sound of the computer can be recorded on Windows only (Electron's loopback capture). */
export const canHearOthers = (): boolean => getBridge().platform === 'win32'

interface RecorderState {
  /** The meeting this window is recording. */
  id: string | null
  startedAt: number
  starting: boolean
  stopping: boolean
  /** Loudness now, 0 to 1, per stream. */
  levels: Record<MeetingTrack, number>
}

export const useRecorder = create<RecorderState>(() => ({
  id: null,
  startedAt: 0,
  starting: false,
  stopping: false,
  levels: { you: 0, others: 0 }
}))

/** One stream's sound on its way to the engine, in order. */
class Track {
  private frames: ArrayBuffer[] = []
  private bytes = 0
  private heard = 0
  private waiting: Array<{ at: number; pcm: ArrayBuffer }> = []
  private sending: Promise<void> | null = null
  capture: MicCapture | null = null

  constructor(
    readonly name: MeetingTrack,
    private readonly id: string,
    private readonly t0: number,
    private readonly ended: () => void
  ) {}

  push = (pcm: ArrayBuffer): void => {
    // the clock of the first frame of a piece: a stream that paused (the computer slept) goes on at the right time
    if (!this.bytes) this.heard = Math.max(0, Math.round(performance.now() - this.t0 - (pcm.byteLength / 2 / TARGET_RATE) * 1000))
    this.frames.push(pcm)
    this.bytes += pcm.byteLength
    if (this.bytes >= PIECE_BYTES) this.cut()
  }

  private cut(): void {
    if (!this.bytes) return
    const all = new Uint8Array(this.bytes)
    let at = 0
    for (const f of this.frames) {
      all.set(new Uint8Array(f), at)
      at += f.byteLength
    }
    this.frames = []
    this.bytes = 0
    this.waiting.push({ at: this.heard, pcm: all.buffer })
    if (this.waiting.length > MAX_WAITING) this.waiting.shift()
    this.sending ??= this.send().finally(() => (this.sending = null))
  }

  private async send(): Promise<void> {
    while (this.waiting.length) {
      const piece = this.waiting[0]!
      try {
        await api.meetings.audio(this.id, this.name, piece.at, piece.pcm)
      } catch (err) {
        const status = err instanceof ApiError ? err.status : 0
        if (status === 0 || status >= 500) {
          await new Promise((r) => window.setTimeout(r, 1000))
          if (this.capture) continue // still recording: try again
        }
        this.waiting = []
        if (status === 409 || status === 404) this.ended()
        return
      }
      if (this.waiting[0] === piece) this.waiting.shift()
    }
  }

  /** The stream ends; what was heard until now still goes out. */
  async finish(): Promise<void> {
    this.close()
    this.cut()
    while (this.sending) await this.sending
  }

  close(): void {
    this.capture?.stop()
    this.capture = null
  }
}

let tracks: Track[] = []

function clear(): void {
  for (const t of tracks) t.close()
  tracks = []
  useRecorder.setState({ id: null, starting: false, stopping: false, levels: { you: 0, others: 0 } })
}

/** The sound this computer plays, without its picture. */
async function computerSound(): Promise<MediaStream> {
  const stream = await navigator.mediaDevices.getDisplayMedia({
    video: true,
    // it is clean already: the clean-up meant for microphones would take parts of it away
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
  })
  // the system only gives sound together with a picture: the picture is dropped before a frame is read
  for (const v of stream.getVideoTracks()) {
    v.stop()
    stream.removeTrack(v)
  }
  if (!stream.getAudioTracks().length) throw new Error("This computer's sound can't be recorded.")
  return stream
}

/** Throws a plain sentence when it can't start; then nothing is recorded. */
export async function startRecording(title: string): Promise<string> {
  const s = useRecorder.getState()
  if (s.id || s.starting) throw new Error('A meeting is already being recorded.')
  useRecorder.setState({ starting: true })
  const others = canHearOthers()
  let id: string | null = null
  try {
    // ask for the sound first: without it there is no meeting to begin
    const sound = others ? await computerSound() : null
    let mic: MicCapture | null = null
    try {
      const t0 = performance.now()
      const level = (name: MeetingTrack, value: number) =>
        useRecorder.setState((st) => ({ levels: { ...st.levels, [name]: Math.max(value, st.levels[name] * 0.9) } }))
      let you: Track | null = null
      let them: Track | null = null
      mic = await startMic((pcm, l) => {
        you?.push(pcm)
        level('you', l)
      })
      id = (await api.meetings.begin(title, others)).id
      you = new Track('you', id, t0, clear)
      you.capture = mic
      tracks = [you]
      if (sound) {
        them = new Track('others', id, t0, clear)
        tracks.push(them)
        them.capture = await streamPcm(sound, (pcm, l) => {
          them?.push(pcm)
          level('others', l)
        })
      }
    } catch (err) {
      mic?.stop()
      sound?.getTracks().forEach((t) => t.stop())
      throw err
    }
  } catch (err) {
    clear()
    if (id) void api.meetings.remove(id).catch(() => undefined)
    throw err
  }
  useRecorder.setState({ id, startedAt: Date.now(), starting: false })
  return id
}

export async function stopRecording(): Promise<void> {
  const { id, stopping } = useRecorder.getState()
  if (!id || stopping) return
  useRecorder.setState({ stopping: true })
  try {
    await Promise.all(tracks.map((t) => t.finish()))
    await api.meetings.stop(id)
  } finally {
    clear()
  }
}

/** The engine says which meeting is recorded now: when it isn't ours any more, both streams end. */
export function meetingEnded(recording: string | null): void {
  const { id, stopping } = useRecorder.getState()
  if (id && id !== recording && !stopping) clear()
}
