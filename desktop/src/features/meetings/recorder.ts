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
import type { MeetingsUpdated, MeetingTrack } from '@/lib/types'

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

/** One meeting this window records. An answer or event that comes late can only touch its own recording. */
interface Session {
  id: string
  /** performance.now() when the meeting began: the clock of its lines. */
  t0: number
  tracks: Track[]
  /** Canceled, stopped, or ended by the engine: whatever is still being set up is turned off again. */
  over: boolean
  /** Sound the engine never got, in ms. */
  lostMs: number
}

/** The user pressed Cancel while it was starting. */
export class StartCanceled extends Error {}

/** How often a piece is sent again while the meeting stops, a second apart. */
const LAST_TRIES = 5

/** One stream's sound on its way to the engine, in order. */
class Track {
  private frames: ArrayBuffer[] = []
  private bytes = 0
  private heard = 0
  private waiting: Array<{ at: number; pcm: ArrayBuffer }> = []
  private sending: Promise<void> | null = null
  private triesLeft = LAST_TRIES
  private readonly name: MeetingTrack
  private readonly session: Session
  capture: MicCapture | null = null

  constructor(name: MeetingTrack, session: Session) {
    this.name = name
    this.session = session
  }

  push = (pcm: ArrayBuffer): void => {
    // the clock of the first frame of a piece: a stream that paused (the computer slept) goes on at the right time
    if (!this.bytes) this.heard = Math.max(0, Math.round(performance.now() - this.session.t0 - msOf(pcm)))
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
    if (this.waiting.length > MAX_WAITING) this.lose([this.waiting.shift()!])
    this.sending ??= this.send().finally(() => (this.sending = null))
  }

  private lose(pieces: Array<{ pcm: ArrayBuffer }>): void {
    for (const p of pieces) this.session.lostMs += msOf(p.pcm)
  }

  private async send(): Promise<void> {
    while (this.waiting.length) {
      const piece = this.waiting[0]!
      try {
        await api.meetings.audio(this.session.id, this.name, piece.at, piece.pcm)
      } catch (err) {
        const status = err instanceof ApiError ? err.status : 0
        if ((status === 0 || status >= 500) && !this.session.over && (this.capture || this.triesLeft-- > 0)) {
          await new Promise((r) => window.setTimeout(r, 1000))
          continue // the engine ignores a piece it already has
        }
        this.lose(this.waiting)
        this.waiting = []
        if (status === 409 || status === 404) clear(this.session)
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

const msOf = (pcm: ArrayBuffer): number => (pcm.byteLength / 2 / TARGET_RATE) * 1000

let current: Session | null = null

function clear(session: Session): void {
  session.over = true
  for (const t of session.tracks) t.close()
  if (current !== session) return
  current = null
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

const level = (name: MeetingTrack, value: number) =>
  useRecorder.setState((st) => ({ levels: { ...st.levels, [name]: Math.max(value, st.levels[name] * 0.9) } }))

/** Throws a plain sentence when it can't start (StartCanceled after Cancel); then nothing is recorded. */
export async function startRecording(title: string): Promise<string> {
  if (current) throw new Error('A meeting is already being recorded.')
  const session: Session = { id: '', t0: 0, tracks: [], over: false, lostMs: 0 }
  current = session
  useRecorder.setState({ starting: true })
  const others = canHearOthers()
  const you = new Track('you', session)
  const them = new Track('others', session)
  session.tracks = others ? [you, them] : [you]
  const stillOn = () => {
    if (session.over) throw new StartCanceled('The recording was stopped before it began.')
  }
  let sound: MediaStream | null = null
  try {
    // ask for the sound first: without it there is no meeting to begin
    if (others) sound = await computerSound()
    stillOn()
    you.capture = await startMic((pcm, l) => {
      if (session.id) you.push(pcm)
      if (!session.over) level('you', l)
    })
    stillOn()
    session.id = (await api.meetings.begin(title, others)).id
    session.t0 = performance.now()
    stillOn()
    if (sound) {
      them.capture = await streamPcm(sound, (pcm, l) => {
        them.push(pcm)
        if (!session.over) level('others', l)
      })
      stillOn()
    }
  } catch (err) {
    clear(session)
    sound?.getTracks().forEach((t) => t.stop())
    if (session.id) void api.meetings.remove(session.id).catch(() => undefined)
    throw err
  }
  useRecorder.setState({ id: session.id, startedAt: Date.now() - (performance.now() - session.t0), starting: false })
  return session.id
}

/** Cancel in the dialog, while the sound or the microphone is still being asked for. */
export function cancelStarting(): void {
  if (current && useRecorder.getState().starting) clear(current)
}

export async function stopRecording(): Promise<void> {
  const session = current
  if (!session || !useRecorder.getState().id || useRecorder.getState().stopping) return
  useRecorder.setState({ stopping: true })
  try {
    await Promise.all(session.tracks.map((t) => t.finish()))
    await api.meetings.stop(session.id, Math.round(session.lostMs))
  } finally {
    clear(session)
  }
}

/** The engine ended a meeting. When it is the one recorded here, both streams end. */
export function meetingEnded({ id, recording }: MeetingsUpdated): void {
  if (current && current.id === id && recording !== id && !useRecorder.getState().stopping) clear(current)
}
