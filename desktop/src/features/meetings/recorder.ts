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
  /** Why the recording ended without the user, for a notice. */
  problem: string | null
}

export const useRecorder = create<RecorderState>(() => ({
  id: null,
  startedAt: 0,
  starting: false,
  stopping: false,
  levels: { you: 0, others: 0 },
  problem: null
}))

/** One meeting this window records. An answer or event that comes late can only touch its own recording. */
interface Session {
  id: string
  /** performance.now() when the meeting began: the clock of its lines. */
  t0: number
  tracks: Track[]
  /** The computer's sound, from the moment it is on. */
  sound: MediaStream | null
  /** Meetings the engine ended while this one had no id yet. */
  ended: Set<string>
  /** Canceled, stopped, or ended by the engine: whatever is still being set up is turned off again. */
  over: boolean
  /** Stop was pressed: nothing new is heard, and Stop reports what was lost. */
  stopping: boolean
  /** Speech the engine never got, in ms. */
  lostMs: number
}

/** The user pressed Cancel while it was starting. */
export class StartCanceled extends Error {}

/** How often a piece is sent again while the meeting stops, a second apart. */
const LAST_TRIES = 5
/** How long Stop waits for the last sound, and then for the engine's answer. */
const LAST_SOUND_MS = 20_000
const STOP_MS = 15_000
/** Quieter than this is not speech: losing it is not worth a warning. */
const SPEECH_LEVEL = 0.01

interface Piece {
  at: number
  pcm: ArrayBuffer
  /** How much of it may be speech, in ms. */
  loud: number
}

/** One stream's sound on its way to the engine, in order. */
class Track {
  private frames: ArrayBuffer[] = []
  private bytes = 0
  private heard = 0
  private loud = 0
  private waiting: Piece[] = []
  private sending: Promise<void> | null = null
  private triesLeft = LAST_TRIES
  private readonly name: MeetingTrack
  private readonly session: Session
  capture: MicCapture | null = null

  constructor(name: MeetingTrack, session: Session) {
    this.name = name
    this.session = session
  }

  push = (pcm: ArrayBuffer, loudness: number): void => {
    // the clock of the first frame of a piece: a stream that paused (the computer slept) goes on at the right time
    if (!this.bytes) this.heard = Math.max(0, Math.round(performance.now() - this.session.t0 - msOf(pcm)))
    this.frames.push(pcm)
    this.bytes += pcm.byteLength
    if (loudness >= SPEECH_LEVEL) this.loud += msOf(pcm)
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
    this.waiting.push({ at: this.heard, pcm: all.buffer, loud: this.loud })
    this.loud = 0
    // the first one is on its way: the engine may still get it
    if (this.waiting.length > MAX_WAITING) this.lose(this.waiting.splice(1, 1))
    this.sending ??= this.send().finally(() => (this.sending = null))
  }

  private lose(pieces: Piece[]): void {
    for (const p of pieces) this.session.lostMs += p.loud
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
        if (status === 409 || status === 404) giveUp(this.session)
        return
      }
      if (this.waiting[0] === piece) this.waiting.shift()
    }
  }

  /** The stream ends; what was heard until now still goes out. */
  async finish(): Promise<void> {
    this.close()
    this.cut()
    const inTime = await within(LAST_SOUND_MS, (async () => {
      while (this.sending) await this.sending
      return true
    })())
    if (inTime) return
    this.lose(this.waiting)
    this.waiting = []
  }

  close(): void {
    this.capture?.stop()
    this.capture = null
  }
}

const msOf = (pcm: ArrayBuffer): number => (pcm.byteLength / 2 / TARGET_RATE) * 1000

/** The answer, or null when it takes too long. */
function within<T>(ms: number, answer: Promise<T>): Promise<T | null> {
  let timer = 0
  const late = new Promise<null>((r) => (timer = window.setTimeout(() => r(null), ms)))
  return Promise.race([answer, late]).finally(() => window.clearTimeout(timer))
}

let current: Session | null = null

function clear(session: Session): void {
  session.over = true
  for (const t of session.tracks) t.close()
  session.sound?.getTracks().forEach((t) => t.stop())
  if (current !== session) return
  current = null
  useRecorder.setState({ id: null, starting: false, stopping: false, levels: { you: 0, others: 0 } })
}

/** The engine ended it: both streams end. Speech it didn't get any more is still counted there. */
function giveUp(session: Session): void {
  if (session.over) return
  clear(session)
  if (session.stopping) return
  void Promise.all(session.tracks.map((t) => t.finish()))
    .then(() => (session.id && session.lostMs ? api.meetings.stop(session.id, Math.round(session.lostMs)) : undefined))
    .catch(() => undefined)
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

/** The microphone of a running recording: when it is unplugged, the next one takes over, else the recording ends. */
async function openMic(session: Session, you: Track): Promise<MicCapture> {
  const mic = await startMic(
    (pcm, l) => {
      if (session.id && !session.stopping) you.push(pcm, l)
      if (!session.over) level('you', l)
    },
    () => {
      if (session.over || session.stopping || you.capture !== mic) return
      mic.stop()
      void openMic(session, you)
        .then((next) => {
          if (session.over || session.stopping) next.stop()
          else you.capture = next
        })
        .catch(() => lost(session, 'Your microphone was disconnected'))
    }
  )
  return mic
}

/** A sound that is gone would be missing from the notes: end the recording and say so. */
function lost(session: Session, what: string): void {
  if (session.over || current !== session) return
  if (useRecorder.getState().starting) {
    clear(session)
    useRecorder.setState({ problem: `${what}, so nothing is recorded.` })
    return
  }
  void stopRecording()
    .catch(() => undefined)
    .finally(() => useRecorder.setState({ problem: `${what}, so the recording ended. The notes are being written.` }))
}

/** Throws a plain sentence when it can't start (StartCanceled after Cancel); then nothing is recorded. */
export async function startRecording(title: string): Promise<string> {
  if (current) throw new Error('A meeting is already being recorded.')
  const session: Session = { id: '', t0: 0, tracks: [], sound: null, ended: new Set(), over: false, stopping: false, lostMs: 0 }
  current = session
  useRecorder.setState({ starting: true, problem: null })
  const others = canHearOthers()
  const you = new Track('you', session)
  const them = new Track('others', session)
  session.tracks = others ? [you, them] : [you]
  const stillOn = () => {
    if (session.over) throw new StartCanceled('The recording was stopped before it began.')
  }
  try {
    // ask for the sound first: without it there is no meeting to begin
    if (others) session.sound = await computerSound()
    stillOn()
    you.capture = await openMic(session, you)
    stillOn()
    const meeting = await api.meetings.begin(title, others)
    session.id = meeting.id
    session.t0 = performance.now()
    if (meeting.status !== 'recording' || session.ended.has(meeting.id)) clear(session) // ended before we knew its id
    stillOn()
    if (session.sound) {
      them.capture = await streamPcm(
        session.sound,
        (pcm, l) => {
          them.push(pcm, l)
          if (!session.over) level('others', l)
        },
        () => lost(session, "This computer's sound stopped")
      )
      stillOn()
    }
  } catch (err) {
    clear(session)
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
  session.stopping = true
  useRecorder.setState({ stopping: true })
  try {
    await Promise.all(session.tracks.map((t) => t.finish()))
    if (!(await within(STOP_MS, api.meetings.stop(session.id, Math.round(session.lostMs)).then(() => true))))
      throw new Error("The engine didn't answer. It ends the recording by itself in a moment.")
  } finally {
    clear(session)
  }
}

/** The engine ended a meeting. When it is the one recorded here, both streams end. */
export function meetingEnded({ id, recording }: MeetingsUpdated): void {
  if (!current || recording === id || useRecorder.getState().stopping) return
  if (!current.id) current.ended.add(id)
  else if (current.id === id) giveUp(current)
}
