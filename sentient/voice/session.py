"""One live voice conversation (the logic behind ``WS /ws/voice``).

Transport-agnostic: the gateway hands in two coroutines, ``send_json`` and
``send_bytes``, and feeds client messages to ``handle_json`` / ``handle_audio``.

Pipeline per utterance::

    PCM frames -> EnergyVAD -> utterance -> STT (thread) -> transcript
      -> Agent.run_turn(channel="voice"|"glasses") -> every chat event forwarded
      -> text_delta -> SentenceSplitter (first clause early) -> TTS per chunk (thread)
      -> audio header + WAV frame (or raw PCM16 frames for devices)
      -> audio_end -> listening

Wake mode (``start.mode: "wake"``)::

    standby --wake word--> wake (+ earcon) -> listening -> ... reply ...
      -> listening for voice.follow_up_seconds (after estimated playback) -> standby

Interruptions:
- ``interrupt`` (or the user talking over a reply) stops synthesis and
  sending at once; the model may keep writing text, which is still forwarded
  and persisted.
- A sound over a reply, or while one is being worked on, is transcribed before
  anything is stopped: Sentient's own voice, a "mhm" and a cough change nothing
  (``turns.what_was_it``).
- Anything else said while a turn is still running cancels that turn (``done``
  with ``cancelled: true``) and starts a new one. An utterance that arrives while
  the previous one is still being transcribed is merged with it, and so is one
  that follows a sentence that stopped on "and" or "um".
- While an approval is pending, a spoken "yes" / "no" answers it.

Translating (#187): ``{"type": "translate", "languages": [mine, theirs]}`` or "translate to Spanish" turns the session
into an interpreter until "stop translating". Each utterance then goes STT in one of the two languages -> the other
language -> TTS, in order; nothing reaches the agent and nothing is saved.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sentient.agent import preview
from sentient.tools.sensitive import mask_in
from sentient.voice.audio import pcm16_resample, wav_duration_s, wav_to_pcm16
from sentient.voice.base import VoiceError
from sentient.voice.farewell import Farewell, match_end_phrase
from sentient.voice.interpreter import (
    LANGUAGES,
    Pair,
    asked_to_start,
    asked_to_stop,
    make_pair,
    translate,
    warm,
)
from sentient.voice.text import SentenceSplitter
from sentient.voice.turns import (
    Spoken,
    is_command,
    is_echo,
    stops_mid_thought,
    what_was_it,
    without_echo,
    words,
)
from sentient.voice.wake import WakeDetector, WakeHit, earcon_wav, has_words, match_wake_phrase

if TYPE_CHECKING:  # pragma: no cover
    from sentient.voice.service import VoiceService
    from sentient.voice.vad import EnergyVAD

log = logging.getLogger(__name__)

SendJSON = Callable[[dict[str, Any]], Awaitable[None]]
SendBytes = Callable[[bytes], Awaitable[None]]
Abort = Callable[[str], Awaitable[None]]

# How much at the end of a part that was an echo is not taken for one: when its last words were one too, and when not
CUT_WORD_MS, ECHO_END_MS = 400, 1200
# Over a reply, look at the words after this much voiced audio, then after this much more; each look is a transcription
RECHECK_MS = (500, 500, 1000)
PAUSE_MS = 240     # and once at a pause: then the last word is whole
CHECK_LAST_MS = 3000  # of what was said: without echo cancellation Sentient's own voice makes one long breath
# The microphone counts as live (#170) from the first audio frame until this long without one, end_utterance or close
MIC_IDLE_S = 1.5
STATES = ("idle", "standby", "listening", "transcribing", "thinking", "speaking")
SPOKEN_CHANNELS = ("voice", "glasses", "phone")
# Channel name handed to Agent.run_turn: it picks the voice role for "voice" and "glasses".
# TODO(core): treat "phone" as a spoken channel in Agent.run_turn / prompt guidance; until then
# phone sessions are stored with channel "phone" but run the agent as "voice".
AGENT_CHANNEL = {"voice": "voice", "glasses": "glasses", "phone": "voice"}
AUDIO_FORMATS = ("wav", "pcm16")
MODES = ("conversation", "wake")

_YES = re.compile(
    r"^(yes|yeah|yep|yup|sure|ok|okay|go ahead|do it|allow( it)?|approve[d]?|confirm(ed)?|please do|affirmative)\b"
)
_NO = re.compile(r"^(no|nope|nah|don'?t|do not|stop|cancel|deny|denied|never ?mind|negative)\b")


def parse_decision(text: str) -> str | None:
    t = re.sub(r"[^\w\s']", " ", text.lower()).strip()
    t = re.sub(r"\s+", " ", t)
    if _NO.match(t):
        return "deny"
    if _YES.match(t):
        return "allow"
    return None


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


@dataclass
class _Judging:
    task: asyncio.Future[None]
    request: int
    pcm: bytes
    began: float
    deliberate: bool


class VoiceSession:
    def __init__(
        self,
        service: VoiceService,
        send_json: SendJSON,
        send_bytes: SendBytes,
        *,
        node: dict[str, Any] | None = None,
        abort: Abort | None = None,
    ):
        self.service = service
        self.app = service.app
        self._send_json = send_json
        self._send_bytes = send_bytes
        self._send_lock = asyncio.Lock()
        self.node = node  # set when a device authenticated with node_token
        self._abort = abort  # closes the socket (the mic indicator's Turn off, #170)
        self.mic_use_id = f"voice:{secrets.token_hex(6)}"
        self._mic_live = False
        self._mic_last = 0.0
        self._mic_watch: asyncio.Task | None = None
        self.session_id: str | None = None
        self.sample_rate = 16000
        self.channel = "voice"
        self.mode = "conversation"
        self.audio_format = "wav"
        self.output_sample_rate = 16000
        self.max_frame_bytes = 0
        self.state = "idle"
        self.vad: EnergyVAD | None = None
        self.wake: WakeDetector | None = None
        self.closed = False
        self.metrics: dict[str, Any] = {}
        self._turn: asyncio.Task | None = None
        self._speaker: asyncio.Task | None = None
        self._generating = False
        self._muted = False
        self._audio_started = False
        self._audio_end_sent = False
        self._sentence_index = 0
        self._transcribing_pcm: bytes | None = None
        self._approvals: dict[str, str] = {}  # call_id -> approval_id
        self._side: set[asyncio.Task] = set()
        self._stop_side: set[asyncio.Task] = set()  # side tasks Stop everything cancels (spoken approval answers)
        self._warned_not_started = False
        self._wake_lock = asyncio.Lock()
        self._follow_up: asyncio.Task | None = None
        self._spoken = Spoken()  # what the client is playing, in monotonic time
        self._speech_at = 0.0  # when the current breath began
        self._breath = 0
        self._over_reply = False  # it began while Sentient could be heard
        self._checks = 0
        self._checked_ms = 0
        self._replacing = asyncio.Lock()
        self._checking = self._checked_pause = False
        self._echo_ms = 0  # how much of the breath, from its start, was Sentient's own voice
        self._judge_lock = asyncio.Lock()
        self._judging: _Judging | None = None  # speech over a reply that is being transcribed
        self._requests = 0  # counts what the user asked, spoken or typed, in the order it was asked
        self._current = 0  # the one being answered
        self._prefix = ""  # the start of a sentence whose rest is being heard now
        self._unfinished = ""  # a sentence that stopped on "and" or "um", while waiting for more
        self.interpreting: Pair | None = None
        self._interpret_lock = asyncio.Lock()  # one sentence at a time, in the order they were said
        self._sentences: set[asyncio.Future[None]] = set()  # being translated or spoken, or waiting for it
        self._said = 0  # the next ``sentence_index``: one translation plays after the other, so it goes on counting
        self._lines = 0
        self._no_voice: set[str] = set()  # languages the user was told no voice here speaks

    # ------------------------------------------------------------------ sending
    async def send(self, obj: dict[str, Any]) -> None:
        if self.closed:
            return
        async with self._send_lock:
            try:
                await self._send_json(obj)
            except Exception as exc:  # socket went away
                log.debug("voice send failed: %s", exc)
                self.closed = True

    async def _send_frames(self, header: dict[str, Any], frames: list[bytes]) -> None:
        """The client pairs each header with the frames after it. So they stay together, and once the header is on its
        way the frames follow, also when the turn is cancelled in between."""
        if self.closed:
            return
        stopped, sender = False, asyncio.current_task()

        async def both() -> None:
            async with self._send_lock:
                # stopped while it waited for its turn to send. The sender may not have noticed yet: it runs after this
                if stopped or self.closed or (sender is not None and sender.cancelling()):
                    return
                try:
                    await self._send_json(header)
                    for frame in frames:
                        await self._send_bytes(frame)
                except Exception as exc:
                    log.debug("voice audio send failed: %s", exc)
                    self.closed = True

        try:
            await asyncio.shield(self._spawn(both()))
        except asyncio.CancelledError:
            stopped = True
            raise

    def _wav_to_output(self, wav: bytes) -> bytes:
        pcm, sr = wav_to_pcm16(wav)
        return pcm16_resample(pcm, sr, self.output_sample_rate)

    async def _deliver_audio(self, header: dict[str, Any], wav: bytes) -> None:
        """Send one synthesized chunk as a WAV frame, or as raw PCM16 frames for devices."""
        if self.audio_format == "pcm16":
            pcm = await asyncio.to_thread(self._wav_to_output, wav)
            step = self.max_frame_bytes or max(2, len(pcm))
            frames = [pcm[i : i + step] for i in range(0, len(pcm), step)] or [b""]
            header = {**header, "format": "pcm16", "sample_rate": self.output_sample_rate,
                      "bytes": len(pcm), "frames": len(frames)}  # fmt: skip
            duration = len(pcm) / 2 / self.output_sample_rate
        else:
            frames, duration = [wav], wav_duration_s(wav)
        self._spoken.add(str(header.get("text") or ""), duration, time.monotonic())
        await self._send_frames(header, frames)

    async def set_state(self, state: str) -> None:
        if state == self.state or self.closed:  # a closed session's leftover turn must not flip idle back
            return
        was_standby = self.state == "standby"
        self.state = state
        await self.send({"type": "state", "state": state, "session_id": self.session_id})
        self.service.publish_state(self.session_id, state)
        if self._mic_live and was_standby != (state == "standby"):
            self.service.mic_on(self)  # listening for the wake word <-> talking: what the mic is for changed
        if self.mode == "wake":
            if state == "listening":
                self._arm_follow_up()
            else:
                self._cancel_follow_up()

    # ------------------------------------------------------------------ client messages
    async def handle_json(self, msg: dict[str, Any]) -> str | None:
        kind = msg.get("type")
        if kind == "start":
            await self.start(msg)
        elif kind == "end_utterance":
            await self.end_utterance()
        elif kind == "interrupt":
            await self.interrupt("client")
        elif kind == "approval.respond":
            await self._resolve_approval(str(msg.get("approval_id")), str(msg.get("decision", "deny")))
        elif kind == "text":
            if not await self._require_started():
                return None
            text = str(msg.get("text") or "").strip()
            if text:
                await self._begin(None, text=text)
        elif kind == "wake":
            if not await self._require_started():
                return None
            if self.state == "standby":  # a device button or UI tap instead of the phrase
                await self._on_wake(WakeHit(""), source="client")
        elif kind == "translate":
            if not await self._require_started():
                return None
            if msg.get("off"):
                await self.stop_interpreting()
                return None
            asked = msg.get("languages")
            pair = make_pair(*asked) if isinstance(asked, list) and len(asked) == 2 else None
            if pair is None:
                await self._error("Pick two different languages that Sentient can translate.")
            else:
                await self._cancel_turn()  # what the assistant was answering is over
                await self.interpret(pair)
        elif kind == "ping":
            await self.send({"type": "pong"})
        elif kind == "stop":
            await self.close()
            return "stop"
        else:
            await self.send({"type": "error", "message": f"unknown message type {kind}", "recoverable": True})
        return None

    async def _error(self, message: str, *, recoverable: bool = True) -> None:
        await self.send({"type": "error", "message": message, "recoverable": recoverable, "session_id": self.session_id})

    async def start(self, msg: dict[str, Any]) -> None:
        await self.stop_interpreting()
        self._current = self._next_request()  # what was said in the conversation before is not a request in this one
        self._judging = None
        for t in list(self._stop_side):
            t.cancel()
        running = self._turn is not None and not self._turn.done()  # another cancel can clear it while this one waits
        async with self._replacing:
            await self._cancel_turn()
            if running:  # the client drops that reply; one that had ended may still be playing
                self._spoken.stop(time.monotonic())
        self._cancel_follow_up()
        self._close_wake()
        try:
            rate = int(msg.get("sample_rate") or 16000)
        except (TypeError, ValueError):
            rate = 16000
        if not 8000 <= rate <= 96000:
            await self.send({"type": "error", "message": f"unsupported sample_rate {rate}", "recoverable": False})
            return
        self.sample_rate = rate
        cfg = self.service.config

        channel = str(msg.get("channel") or "").strip().lower()
        if channel not in SPOKEN_CHANNELS:
            kind = str((self.node or {}).get("kind") or "")
            channel = kind if kind in ("glasses", "phone") else "voice"
        fmt = str(msg.get("audio_format") or "wav").strip().lower()
        if fmt not in AUDIO_FORMATS:
            await self.send({"type": "error", "message": f"unsupported audio_format {fmt}; using wav", "recoverable": True})
            fmt = "wav"
        try:
            out_rate = int(msg.get("output_sample_rate") or rate)
        except (TypeError, ValueError):
            out_rate = rate
        try:
            max_frame = max(0, int(msg.get("max_frame_bytes") or 0))
        except (TypeError, ValueError):
            max_frame = 0
        mode = str(msg.get("mode") or "conversation").strip().lower()
        if mode not in MODES:
            await self.send({"type": "error", "message": f"unknown mode {mode}; using conversation", "recoverable": True})
            mode = "conversation"
        self.channel, self.audio_format, self.mode = channel, fmt, mode
        self.output_sample_rate = min(48000, max(8000, out_rate))
        self.max_frame_bytes = max_frame - max_frame % 2

        store = self.app.store
        sid = msg.get("session_id") or None
        if sid and await store.get_session(str(sid)) is None:
            await self.send({"type": "error", "message": f"unknown session {sid}; starting a new one", "recoverable": True})
            sid = None
        node_id = str((self.node or {}).get("node_id") or "") or None  # a device's chats can be forgotten with it (#153)
        self.session_id = str(sid) if sid else await store.create_session(channel=self.channel, node_id=node_id)
        self.vad = self.service.make_vad(rate)
        ready: dict[str, Any] = {
            "type": "ready",
            "session_id": self.session_id,
            "stt": cfg.stt_provider,
            "tts": cfg.tts_provider,
            "sample_rate": rate,
            "channel": self.channel,
            "mode": self.mode,
            "audio_format": self.audio_format,
        }
        if self.audio_format == "pcm16":
            ready["output_sample_rate"] = self.output_sample_rate
        if self.node is not None:
            ready["node_id"] = self.node.get("node_id")
        wake_problem: str | None = None
        if self.mode == "wake":
            try:
                self.wake = self.service.make_wake_detector()
                ready["wake"] = self.wake.status()
                wake_problem = self.wake.error
            except Exception as exc:
                wake_problem = str(exc)
                ready["wake"] = {"engine": cfg.wake_engine, "phrase": cfg.wake_word, "ready": False, "error": wake_problem}
        await self.send(ready)
        self.service.warm()
        if self.mode != "wake":
            await self.set_state("listening")
            return
        await self.set_state("standby")
        if wake_problem:
            await self._error(f"wake word unavailable: {wake_problem}")
        elif self.wake is not None and not self.wake.ready:
            self._spawn(self._prepare_wake(self.wake))

    def retry_wake(self) -> None:
        """Speech recognition arrived on this computer: listen for the wake word if that had failed."""
        if self.closed or self.wake is None or not self.wake.error or self.wake.streaming:
            return
        self.wake.close()
        self.wake = self.service.make_wake_detector()
        if not self.wake.error:
            self._spawn(self._prepare_wake(self.wake))

    async def _prepare_wake(self, detector: WakeDetector) -> None:
        try:
            await detector.prepare()
        except Exception as exc:
            log.warning("wake detector failed to load: %s", exc)
            await self._error(f"wake word unavailable: {exc}")

    async def _require_started(self) -> bool:
        if self.vad is not None and self.session_id is not None:
            return True
        if not self._warned_not_started:
            self._warned_not_started = True
            await self.send({"type": "error", "message": "send {\"type\": \"start\"} first", "recoverable": True})
        return False

    async def handle_audio(self, pcm16: bytes) -> None:
        if self.closed or not await self._require_started():
            return
        self._mic_heard()
        assert self.vad is not None
        events = self.vad.feed(pcm16)
        if any(ev.kind == "speech_start" for ev in events):
            self._speech_at = time.monotonic() - self.vad.voiced_ms / 1000
            self._breath += 1
            self._over_reply = self._can_be_heard()
            self._checked_pause = False
            self._checks = self._checked_ms = self._echo_ms = 0
        if self.state == "standby":
            await self._standby_audio(pcm16, events)
            return
        # not while an approval waits: that is an answer to the question, and what follows it should still be heard
        # and not while translating: nobody is interrupting, the other person just answers
        if (
            self.service.config.barge_in and self.vad.in_speech and not self._approvals and self.interpreting is None
            and self._can_be_heard()
        ):  # fmt: skip
            self._over_reply = True  # also a sound that began before the reply: it may be a noise
            self._look_who_is_talking()
        for ev in events:
            if ev.kind == "utterance":
                await self._on_utterance(ev.pcm, wait_ms=self.vad.silence_ms if ev.reason == "silence" else 0)

    async def end_utterance(self) -> None:
        """Push-to-talk release. Always processes what was said, even in standby."""
        if not await self._require_started():
            return
        assert self.vad is not None
        self._mic_quiet()  # push to talk released: the device stops sending audio
        ev = self.vad.flush()
        if ev is None:
            if self.state != "standby" and (self._turn is None or self._turn.done()):
                await self.set_state("listening")
            return
        await self._on_utterance(ev.pcm, deliberate=True)

    # ------------------------------------------------------------------ wake word
    async def _standby_audio(self, pcm16: bytes, events: list) -> None:
        detector = self.wake
        if detector is None or detector.error:
            return
        if detector.streaming:
            try:
                hit = await detector.feed(pcm16, self.sample_rate)
            except Exception as exc:
                log.warning("wake detector failed: %s", exc)
                return
            if hit is not None and self.state == "standby" and not self.closed:
                assert self.vad is not None
                self.vad.restart_segment()  # the rest of this breath becomes the utterance
                await self._on_wake(hit)
            return
        for ev in events:
            if ev.kind == "utterance":
                self._spawn(self._check_wake_segment(ev.pcm))

    async def _check_wake_segment(self, pcm: bytes) -> None:
        async with self._wake_lock:  # one detector transcription at a time, in order
            if self.closed or self.wake is None:
                return
            if self.state != "standby":
                # woken while this segment waited (e.g. "hey sentient" ... pause ... "what's the time")
                await self._on_utterance(pcm)
                return
            try:
                hit = await self.wake.check_segment(pcm, self.sample_rate)
            except VoiceError as exc:
                await self._error(f"wake word check failed: {exc}")
                return
            except Exception:
                log.exception("wake word check failed")
                return
            if hit is None or self.state != "standby" or self.closed:
                return
            await self._on_wake(hit)
            if hit.has_command:  # "hey sentient what's the weather" in one breath
                await self._begin(pcm, wake_hit=hit)

    async def _on_wake(self, hit: WakeHit, *, source: str = "voice") -> None:
        msg: dict[str, Any] = {"type": "wake", "phrase": hit.phrase, "source": source, "session_id": self.session_id}
        if hit.score is not None:
            msg["score"] = hit.score
        await self.send(msg)
        if self.service.config.wake_earcon:
            header = {"type": "audio", "format": "wav", "sentence_index": -1, "text": "", "earcon": True,
                      "session_id": self.session_id}  # fmt: skip
            try:
                await self._deliver_audio(header, earcon_wav())
            except Exception as exc:
                log.debug("earcon failed: %s", exc)
        await self.set_state("listening")

    def _arm_follow_up(self) -> None:
        self._cancel_follow_up()
        if self.closed or self.interpreting is not None:  # no wake word between two people's sentences
            return
        self._follow_up = asyncio.get_running_loop().create_task(
            self._follow_up_timer(), name=f"voice-follow-up:{self.session_id}"
        )
        self.service.track(self._follow_up)

    def _cancel_follow_up(self) -> None:
        task, self._follow_up = self._follow_up, None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def _follow_up_delay(self) -> float:
        window = float(self.service.config.follow_up_seconds)
        return window + max(0.0, self._spoken.until - time.monotonic())

    async def _follow_up_timer(self) -> None:
        """Back to standby once nothing happened for follow_up_seconds after playback ended."""
        delay = self._follow_up_delay()
        was_busy = False
        while True:
            await asyncio.sleep(delay)
            if self.closed or self.mode != "wake" or self.state != "listening":
                return
            busy = (
                (self._turn is not None and not self._turn.done())
                or (self.vad is not None and self.vad.in_speech)
                or self._wake_lock.locked()
            )
            if busy:
                was_busy, delay = True, 0.25
                continue
            if was_busy:  # a full window again after whatever kept us busy
                was_busy, delay = False, self._follow_up_delay()
                continue
            break
        self._follow_up = None
        if self.vad is not None:
            self.vad.reset()
        if self.wake is not None:
            self.wake.reset()
        await self.set_state("standby")

    def _close_wake(self) -> None:
        if self.wake is not None:
            with contextlib.suppress(Exception):
                self.wake.close()
            self.wake = None

    # ------------------------------------------------------------------ turn control
    async def _on_utterance(self, pcm: bytes, *, wait_ms: int = 0, deliberate: bool = False) -> None:
        """``wait_ms``: the silence that ended it. ``deliberate``: push to talk, so it is meant for Sentient."""
        if self.interpreting is not None:
            task = self._spawn(self._interpret_one(pcm, self._speech_at), cancel_on_stop=True)
            self._sentences.add(task)
            task.add_done_callback(self._sentences.discard)
            return
        prefix = ""
        earlier = self._judging
        if (
            earlier is not None and not earlier.task.done()  # still transcribing: treat as one utterance
            and earlier.request > self._current and earlier.deliberate == deliberate
        ):  # fmt: skip
            earlier.task.cancel()
            self._start_judging(earlier.pcm + pcm, wait_ms, deliberate, earlier.began)
            return
        if self._turn is not None and not self._turn.done():
            if self._transcribing_pcm is not None:
                pcm, prefix = self._transcribing_pcm + pcm, self._prefix  # still transcribing: treat as one utterance
            elif self._unfinished:
                prefix = self._unfinished
            elif self._approvals or not deliberate:
                self._start_judging(pcm, wait_ms, deliberate, self._speech_at)
                return
        elif self._over_reply and not deliberate:
            self._start_judging(pcm, wait_ms, deliberate, self._speech_at)
            return
        await self._begin(pcm, prefix=prefix, wait_ms=0 if deliberate else wait_ms)

    async def _begin(
        self, pcm: bytes | None, *, text: str | None = None, wake_hit: WakeHit | None = None, prefix: str = "",
        wait_ms: int = 0, heard: dict[str, Any] | None = None, started: float | None = None, request: int | None = None,
    ) -> None:
        """``heard``: the metrics of a ``text`` that was spoken, ``started``: when its last word ended. ``request``: its
        place among what the user asked, when that was taken earlier."""
        request = self._next_request() if request is None else request
        self._current = max(self._current, request)
        async with self._replacing:  # two at once would both start a turn, and only one could be stopped
            if request < self._current:  # something newer was asked while the turn before was ending
                return
            await self._cancel_turn()
            if request < self._current:
                return
            self._prefix = prefix
            self._spoken = Spoken()  # the client drops what it was playing when the transcript arrives
            metrics = heard or ({"wait_ms": wait_ms} if pcm is not None else {})
            self._turn = asyncio.create_task(
                self._pipeline(pcm, text, wake_hit, metrics, started), name=f"voice-turn:{self.session_id}"
            )
            self.service.track(self._turn)

    def _next_request(self) -> int:
        self._requests += 1
        return self._requests

    def _start_judging(self, pcm: bytes, wait_ms: int, deliberate: bool, began: float) -> None:
        request = self._next_request()
        task = self._spawn(self._judge(pcm, wait_ms, deliberate, began, request), cancel_on_stop=True)
        self._judging = _Judging(task, request, pcm, began, deliberate)

    def _can_be_heard(self) -> bool:
        """Whether Sentient's voice may be coming out of the speakers right now."""
        return (self.state == "speaking" and not self._muted) or self._spoken.playing(time.monotonic())

    def _sound(self, text: str, began: float) -> str:
        now = time.monotonic()
        asked = bool(self._approvals) or self._spoken.asked(now)
        # a few words could be anybody's, so when they were said counts; a longer stretch of the same words is no chance
        playing = self._spoken.words(began, now, whole=len(words(text)) >= 4)
        return what_was_it(text, playing, asked=asked)

    def _look_who_is_talking(self) -> None:
        """Transcribe what was said so far, every now and then and at the first pause."""
        vad = self.vad
        assert vad is not None
        if not vad.pause_ms:
            self._checked_pause = False
        paused = vad.pause_ms >= PAUSE_MS and vad.voiced_ms >= 200 and not self._checked_pause
        due = vad.voiced_ms - self._checked_ms >= RECHECK_MS[min(self._checks, len(RECHECK_MS) - 1)]
        if self._checking or not (paused or due):
            return
        self._checks += 1
        self._checked_ms, self._checked_pause, self._checking = vad.voiced_ms, paused, True
        before = max(0, vad.speech_ms - CHECK_LAST_MS)
        self._spawn(self._check_barge_in(vad.last_speech(CHECK_LAST_MS), before, self._breath, whole=paused))

    async def _check_barge_in(self, pcm: bytes, before_ms: int, breath: int, *, whole: bool) -> None:
        """Somebody is talking over the reply: stop it as soon as the words show it's the user. ``before_ms``: how much
        of the breath came before ``pcm``. ``whole``: it doesn't end in the middle of a word."""
        began, current = time.monotonic() - len(pcm) / 2 / self.sample_rate, self._current
        try:
            text = await self.service.transcribe_pcm(pcm, self.sample_rate)
        except VoiceError as exc:  # the whole utterance is transcribed later, and reports it
            log.debug("could not check who is talking: %s", exc)
            return
        finally:
            self._checking = False
        if current != self._current:  # a newer request started meanwhile: these words were not over its reply
            return
        if self.closed or breath != self._breath or self.vad is None or not self.vad.in_speech or not self._can_be_heard():
            return
        heard = words(text)
        if not whole and not is_command(heard):  # the last word was cut in half: "Light up" for "Lighthouses w..."
            heard = heard[:-1]
            if len(heard) < 2:
                return
        sound = self._sound(" ".join(heard), began)
        if sound == "echo" and before_ms <= self._echo_ms:  # nothing unknown in between
            # all but the end: a word cut in half, or more when the last words may be the user starting to talk
            playing = self._spoken.words(began, time.monotonic(), whole=True)
            spare = CUT_WORD_MS if is_echo(heard[-2:], playing) else ECHO_END_MS
            self._echo_ms = max(self._echo_ms, before_ms + int(len(pcm) / 2 / self.sample_rate * 1000) - spare)
        elif sound == "user":
            # only what is known to be an echo goes: "Don't" may have come before the part that was checked
            echo = min(before_ms, self._echo_ms)
            self.vad.drop_speech_before(echo)
            self._speech_at += echo / 1000
            self._echo_ms = 0
            await self._cut_in()

    async def _cut_in(self) -> None:
        """The user took the turn: quiet, now."""
        if self._turn is not None and not self._turn.done():
            await self.interrupt("barge_in")
        elif self._spoken.playing(time.monotonic()):  # the turn is over, but the client is still playing it
            self._spoken.stop(time.monotonic())
            await self.send({"type": "audio_stop", "session_id": self.session_id, "reason": "barge_in"})

    async def _judge(self, pcm: bytes, wait_ms: int, deliberate: bool, began: float, request: int) -> None:
        """Something was said over a reply, or while one is being worked on: find out what before stopping anything."""
        started = time.perf_counter()
        async with self._judge_lock:  # in order
            if self._approvals:
                await self.set_state("transcribing")
            try:
                text = await self.service.transcribe_pcm(pcm, self.sample_rate)
            except VoiceError as exc:
                await self._error(str(exc))
                text = ""
            if self._judging is not None and self._judging.request == request:
                self._judging = None
            if request < self._current:  # the user asked something else meanwhile, such as by typing
                return
            stt_ms = _ms(started)
            sound = "user" if deliberate and has_words(text) else self._sound(text, began)
            if sound != "user":
                log.debug("ignored a sound while busy: %s", sound)
                if self.state == "transcribing":
                    await self.set_state("listening")
                return
            if self._approvals:
                await self._answer_approval(text)
                return
            await self._cut_in()
            if request < self._current:  # or while the client was told to stop
                return
            if not deliberate:
                text = without_echo(text, self._spoken.words(began, time.monotonic(), whole=True))
            heard = {"wait_ms": wait_ms, "audio_ms": int(len(pcm) / 2 / self.sample_rate * 1000), "stt_ms": stt_ms}
            await self._begin(None, text=text, heard=heard, started=started, request=request)

    async def _cancel_turn(self) -> None:
        turn = self._turn
        if turn is not None and not turn.done():
            turn.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await turn
        if self._turn is turn:  # else a newer one began meanwhile
            self._turn = None

    async def stop_turn(self) -> bool:
        """Stop everything: cancel the reply being heard or spoken and go back to listening."""
        active = (self._turn is not None and not self._turn.done()) or self.state in {"transcribing", "thinking", "speaking"}
        await self.stop_interpreting()
        # a spoken answer to an approval can start a new turn once transcribed: cancel it first
        answering = [t for t in self._stop_side if not t.done()]
        for t in answering:
            t.cancel()
        for t in answering:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        await self._cancel_turn()
        if self._speaker is not None and not self._speaker.done():
            self._speaker.cancel()
        if active:
            await self.set_state("listening")
        return active

    async def interrupt(self, reason: str = "client") -> None:
        """Stop speaking now. Text generation (if any) continues silently."""
        self._spoken.stop(time.monotonic())
        active = self._turn is not None and not self._turn.done()
        if not active:
            self._muted = self._muted or self.interpreting is not None  # the rest of this translation stays a caption
            if self.state != "standby":
                await self.set_state("listening")
            return
        if self._muted:
            return
        self._muted = True
        if self._speaker is not None and not self._speaker.done():
            self._speaker.cancel()
        if not self._audio_end_sent:
            self._audio_end_sent = True
            await self.send({"type": "audio_end", "session_id": self.session_id, "interrupted": True, "reason": reason})
        await self.set_state("listening")

    # ------------------------------------------------------------------ pipeline
    async def _pipeline(
        self, pcm: bytes | None, text: str | None, wake_hit: WakeHit | None, metrics: dict[str, Any], started: float | None
    ) -> None:
        started = time.perf_counter() if started is None else started
        self.metrics = metrics
        try:
            if text is None:
                assert pcm is not None
                self._transcribing_pcm = pcm
                await self.set_state("transcribing")
                self.metrics["audio_ms"] = int(len(pcm) / 2 / self.sample_rate * 1000)
                try:
                    text = await self.service.transcribe_pcm(pcm, self.sample_rate)
                except VoiceError as exc:
                    await self._error(str(exc))
                    await self.set_state("listening")
                    return
                finally:
                    self._transcribing_pcm = None
                self.metrics["stt_ms"] = _ms(started)
                if wake_hit is not None:  # drop the wake phrase heard at the start of the same breath
                    m = match_wake_phrase(text, wake_hit.phrase, self.service.config.wake_sensitivity)
                    if m is not None:
                        text = m.remainder
                prefix, more = self._prefix, has_words(text)
                if prefix:
                    text = f"{prefix} {text}" if more else prefix
                if not has_words(text):
                    await self.set_state("listening")
                    return
                if more:
                    await self._wait_for_the_rest(text)
                await self.send(
                    {"type": "transcript", "text": text, "final": True, "session_id": self.session_id,
                     "stt_ms": self.metrics["stt_ms"]}
                )
            else:
                await self._wait_for_the_rest(text)
                stt = {"stt_ms": metrics["stt_ms"]} if "stt_ms" in metrics else {}
                await self.send({"type": "transcript", "text": text, "final": True, "session_id": self.session_id, **stt})
            pair = asked_to_start(text, self.app.config.assistant.language)
            if pair is not None:
                await self.interpret(pair, aloud=True)
                return
            cfg = self.app.config
            lang = cfg.voice.stt_language or cfg.assistant.language
            farewell = match_end_phrase(text, lang, names=[cfg.assistant.name])
            if farewell is not None:
                await self._end_conversation(farewell, started, text)
                return
            await self._run_turn(text, started)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("voice turn failed")
            await self._error(str(exc), recoverable=False)
            await self.set_state("listening")

    # ------------------------------------------------------------------ spoken translation (#187)
    async def interpret(self, pair: Pair, *, aloud: bool = False) -> None:
        """From now on, say what is said in one of the two languages in the other one. ``aloud``: it was asked for by
        voice, so say that it started too."""
        await self._drop_sentences()
        self.interpreting = pair
        self._said = 0
        self._no_voice = set()
        self._cancel_follow_up()
        await self._translating()
        if aloud:
            mine, theirs = pair.names()
            self._muted = False
            await self._say(f"Translating between {mine} and {theirs}. Say stop translating to end.", "en")
            if self.interpreting != pair:  # stopped meanwhile
                await self.set_state("listening")
                return
        # after that, so it isn't slowed down
        self.service.track(asyncio.get_running_loop().create_task(warm(self.app.llm, pair), name="voice:warm-translator"))
        await self.set_state("listening")

    async def stop_interpreting(self) -> bool:
        if self.interpreting is None:
            return False
        self.interpreting = None
        await self._drop_sentences()
        await self._translating()
        if self.state == "listening" and self.mode == "wake":
            self._arm_follow_up()
        return True

    async def _drop_sentences(self) -> None:
        """Nothing said before this moment is translated or spoken any more, also not what the client still plays."""
        self._muted = True
        me = asyncio.current_task()
        tasks = [t for t in self._sentences if t is not me and not t.done()]  # not the one that heard "stop translating"
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._said:
            self._spoken.stop(time.monotonic())
            await self.send({"type": "audio_end", "session_id": self.session_id, "sentences": self._said,
                             "interrupted": True, "reason": "cancelled"})
            self._said = 0

    async def _translating(self, line: dict[str, Any] | None = None) -> None:
        """Tell the client, and the phone that shows the captions: a new sentence, or that it began or ended."""
        pair = self.interpreting
        if line is not None:
            await self.send({"type": "translation", "session_id": self.session_id, **line})
        else:
            codes = [pair.mine, pair.theirs] if pair else []
            await self.send({"type": "translating", "session_id": self.session_id, "on": pair is not None, "languages": codes})
        self.service.publish_caption(self, line)

    async def _interpret_one(self, pcm: bytes, began: float) -> None:
        async with self._interpret_lock:
            pair, started = self.interpreting, time.perf_counter()
            if pair is None or self.closed:
                return
            if self._muted:  # what was playing was stopped: the client starts its queue again
                self._said = 0
            self._muted = False  # here, so an ``interrupt`` from now on counts
            await self.set_state("transcribing")
            try:
                text, source = await self.service.transcribe_in(pcm, self.sample_rate, pair)
                playing = self._spoken.words(began, time.monotonic(), whole=True)
                rest = without_echo(text, playing)
                stop = asked_to_stop(text) or asked_to_stop(rest)  # first: Sentient has just said these words itself
                if not stop and (not has_words(text) or is_echo(words(text), playing)):  # a noise, or its own voice
                    return
                text = rest
                if stop:
                    await self.stop_interpreting()
                    self._muted = False
                    await self._say("I stopped translating.", "en")
                    return
                target = pair.other(source)
                await self.set_state("thinking")
                lost: list[str] = []
                try:
                    said, lost = await translate(self.app.llm, text, source, target)
                except Exception as exc:
                    log.warning("translation failed: %s", exc)
                    said = ""
                if self.interpreting != pair:
                    return
                self._lines += 1
                line: dict[str, Any] = {"id": self._lines, "from": source, "to": target, "text": text, "translation": said}
                speaks = bool(said) and await self.service.voice_for(target) is not None
                if not said:
                    line["note"] = "This couldn't be translated. Say it again."
                elif lost:  # most of all a time or a price: whoever reads along can point at the right one
                    line["note"] = f"Check this one: it may not say {' and '.join(lost)}."
                elif not speaks and target not in self._no_voice:  # said once, not under every sentence
                    self._no_voice.add(target)
                    line["note"] = f"No voice here speaks {LANGUAGES[target][0]}, so the translation is only shown."
                line["ms"] = _ms(started)
                await self._translating(line)
                if speaks:
                    await self._say(said, target)
            except VoiceError as exc:
                await self._error(str(exc))
            finally:
                await self.set_state("listening")

    async def _say(self, text: str, code: str) -> None:
        """Say ``text`` in a voice that speaks ``code``; quietly nothing when there is none."""
        voice = await self.service.voice_for(code)
        if voice is None:
            return
        splitter, sent = SentenceSplitter(), False
        for sentence in [*splitter.feed(text), *splitter.flush()]:
            if self._muted or self.closed:
                break
            wav = await self.service.synthesize(sentence, voice)
            if self._muted:
                break
            await self.set_state("speaking")
            index, self._said, sent = self._said, self._said + 1, True  # before it goes out: a stop then ends it too
            await self._deliver_audio({"type": "audio", "format": "wav", "sentence_index": index, "text": sentence,
                                       "language": code, "session_id": self.session_id}, wav)
        if sent and not self._muted:
            await self.send({"type": "audio_end", "session_id": self.session_id, "sentences": self._said})

    async def _wait_for_the_rest(self, text: str) -> None:
        """The sentence stopped on "and" or "um". More speech in time becomes one utterance with it (``_on_utterance``
        cancels this turn); otherwise it goes ahead as it is. Only for speech that a silence ended: not push to talk."""
        wait = self.service.config.unfinished_wait_ms / 1000
        if not wait or not self.metrics.get("wait_ms") or not stops_mid_thought(text):
            return
        self._unfinished = text.rstrip(" .,\u2026")
        try:
            await self.set_state("listening")
            await asyncio.sleep(wait)
            while self.vad is not None and self.vad.in_speech and not self.closed:  # no more audio comes after that
                await asyncio.sleep(0.05)
        finally:
            self._unfinished = ""

    async def _end_conversation(self, farewell: Farewell, started: float, user_text: str | None = None) -> None:
        """Say a short goodbye without calling the model, emit ``ended``, then go to standby or close."""
        self._muted = False
        self._audio_started = False
        self._audio_end_sent = False
        self._sentence_index = 0
        self._approvals = {}
        sentences = 0
        voice = await self.service.voice_for(farewell.language)
        if voice is not None:
            t0 = time.perf_counter()
            try:
                wav = await self.service.synthesize(farewell.reply, voice)
            except VoiceError as exc:
                await self._error(str(exc))
            else:
                if not self._muted:
                    self.metrics["tts_ms"] = _ms(t0)
                    self.metrics["first_tts_ms"] = _ms(t0)
                    self.metrics["first_audio_ms"] = _ms(started)
                    self._audio_started = True
                    await self.set_state("speaking")
                    header = {
                        "type": "audio",
                        "format": "wav",
                        "sentence_index": 0,
                        "text": farewell.reply,
                        "language": farewell.language,
                        "session_id": self.session_id,
                    }
                    try:
                        if not self._muted:
                            await self._deliver_audio(header, wav)
                            sentences = 1
                    except Exception as exc:
                        log.warning("voice goodbye delivery failed: %s", exc)
                        await self._error(f"could not send audio: {exc}")
        store = getattr(self.app, "store", None)
        if store is not None and self.session_id is not None and hasattr(store, "add_message"):
            try:
                if user_text is not None:
                    await store.add_message(self.session_id, "user", user_text)
                await store.add_message(self.session_id, "assistant", farewell.reply)
            except Exception as exc:
                log.warning("could not persist farewell exchange: %s", exc)
        await self.send({"type": "text_delta", "text": farewell.reply, "session_id": self.session_id})
        await self.send({"type": "done", "content": farewell.reply, "session_id": self.session_id})
        self.metrics["total_ms"] = _ms(started)
        if not self._audio_end_sent:
            self._audio_end_sent = True
            await self.send(
                {"type": "audio_end", "session_id": self.session_id, "sentences": sentences, "metrics": dict(self.metrics)}
            )
        await self.send(
            {
                "type": "ended",
                "reason": "end_phrase",
                "phrase": farewell.phrase,
                "mode": self.mode,
                "session_id": self.session_id,
            }
        )
        if self.mode == "wake":
            if self.vad is not None:
                self.vad.reset()
            if self.wake is not None:
                self.wake.reset()
            self._current = self._next_request()  # what was said during the goodbye must not start a turn in standby
            self._judging = None
            await self.set_state("standby")
            return
        await self.service.close_session(self, cancel_turn=False)
        if self._abort is not None:
            try:
                await self._abort("end_phrase")
            except Exception as exc:
                log.debug("voice socket close failed: %s", exc)

    async def _run_turn(self, text: str, started: float) -> None:
        agent = self.app.agent
        if agent is None:
            raise VoiceError("the assistant is not running")
        assert self.session_id is not None
        self._generating = True
        self._muted = False
        self._audio_started = False
        self._audio_end_sent = False
        self._sentence_index = 0
        self._approvals = {}
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._speaker = asyncio.create_task(self._speak_loop(queue, started))
        splitter = SentenceSplitter(first_clause_chars=self.service.config.tts_first_clause_chars)
        await self.set_state("thinking")

        def enqueue(sentences: list[str]) -> None:
            if not self._muted:
                for s in sentences:
                    self.metrics.setdefault("first_sentence_ms", _ms(started))
                    queue.put_nowait(s)

        gen = agent.run_turn(self.session_id, text, channel=AGENT_CHANNEL.get(self.channel, "voice"))
        try:
            async for event in gen:
                etype = event.type
                if etype == "text_delta":
                    self.metrics.setdefault("first_token_ms", _ms(started))
                    enqueue(splitter.feed(event.text))
                elif etype == "tool_call":
                    enqueue(splitter.flush())
                elif etype == "approval_request":
                    enqueue(splitter.flush())
                    self._approvals[event.call_id] = event.approval_id
                    said = (getattr(event, "warning", None), getattr(event, "untrusted", None))  # #143, ADR 0018
                    why = "".join(f" {text}" for text in said if text)
                    enqueue([f"I need your approval to use {event.name.replace('_', ' ')}.{why} Say yes or no."])
                elif etype == "tool_result":
                    self._approvals.pop(event.call_id, None)
                elif etype in {"done", "error"}:
                    enqueue(splitter.flush())
                data = event.model_dump()
                if etype in {"tool_call", "approval_request"}:  # they reach a phone or glasses before the user answers (#575)
                    data["arguments"] = mask_in(event.arguments)
                if etype == "approval_request":
                    data["preview"] = preview.for_phone(event.name, event.arguments, event.preview)
                await self.send(data)
        except asyncio.CancelledError:
            self._generating = False
            self._approvals = {}
            if self._speaker is not None and not self._speaker.done():
                self._speaker.cancel()
            await self.send({"type": "done", "content": "", "session_id": self.session_id, "cancelled": True})
            if self._audio_started and not self._audio_end_sent:
                self._audio_end_sent = True
                await self.send({"type": "audio_end", "session_id": self.session_id, "interrupted": True, "reason": "cancelled"})
            raise
        finally:
            self._generating = False
            with contextlib.suppress(BaseException):
                await gen.aclose()

        self._approvals = {}
        queue.put_nowait(None)
        try:
            await self._speaker
        except asyncio.CancelledError:
            me = asyncio.current_task()
            if me is not None and me.cancelling():  # the turn itself was cancelled, not just the speaker
                if self._audio_started and not self._audio_end_sent:
                    self._audio_end_sent = True
                    await self.send({"type": "audio_end", "session_id": self.session_id, "interrupted": True, "reason": "cancelled"})
                raise
        self.metrics["total_ms"] = _ms(started)
        if not self._audio_end_sent:
            self._audio_end_sent = True
            await self.send(
                {"type": "audio_end", "session_id": self.session_id, "sentences": self._sentence_index,
                 "metrics": dict(self.metrics)}
            )
        await self.set_state("listening")

    async def _speak_loop(self, queue: asyncio.Queue[str | None], started: float) -> None:
        while True:
            sentence = await queue.get()
            if sentence is None:
                return
            if self._muted:
                continue
            t0 = time.perf_counter()
            try:
                wav = await self.service.synthesize(sentence)
            except VoiceError as exc:
                await self._error(str(exc))
                continue
            self.metrics["tts_ms"] = self.metrics.get("tts_ms", 0) + _ms(t0)
            if self._muted:
                continue
            if not self._audio_started:
                self._audio_started = True
                self.metrics["first_tts_ms"] = _ms(t0)
                self.metrics["first_audio_ms"] = _ms(started)
            await self.set_state("speaking")
            header = {"type": "audio", "format": "wav", "sentence_index": self._sentence_index,
                      "text": sentence, "session_id": self.session_id}
            self._sentence_index += 1
            try:
                await self._deliver_audio(header, wav)
            except Exception as exc:  # undecodable provider output
                log.warning("voice audio delivery failed: %s", exc)
                await self._error(f"could not send audio: {exc}")
            if queue.empty() and self._approvals:
                await self.set_state("listening")  # waiting for the user's answer

    # ------------------------------------------------------------------ approvals
    async def _resolve_approval(self, approval_id: str, decision: str) -> None:
        ok = self.app.approvals.resolve(approval_id, decision)
        for call_id, aid in list(self._approvals.items()):
            if aid == approval_id:
                self._approvals.pop(call_id, None)
        await self.send({"type": "approval.ack", "approval_id": approval_id, "resolved": ok})
        if ok and self._generating:
            await self.set_state("thinking")

    async def _answer_approval(self, text: str) -> None:
        cfg = self.app.config
        lang = cfg.voice.stt_language or cfg.assistant.language
        if match_end_phrase(text, lang, names=[cfg.assistant.name]) is not None:
            await self._begin(None, text=text)  # cancels pending turn and ends the conversation
            return
        await self.send({"type": "transcript", "text": text, "final": True, "session_id": self.session_id})
        decision = parse_decision(text)
        pending = list(self._approvals.values())
        if decision is not None and pending:
            for approval_id in pending:
                await self._resolve_approval(approval_id, decision)
            return
        await self._begin(None, text=text)  # not an answer: treat it as a new request

    def _spawn(self, coro: Awaitable[None], *, cancel_on_stop: bool = False) -> asyncio.Future[None]:
        task = asyncio.ensure_future(coro)
        self._side.add(task)
        task.add_done_callback(self._side.discard)
        if cancel_on_stop:  # Stop everything cancels it (stop_turn)
            self._stop_side.add(task)
            task.add_done_callback(self._stop_side.discard)
        self.service.track(task)
        return task

    # ------------------------------------------------------------------ shutdown
    async def close(self, *, cancel_turn: bool = True) -> None:
        self._mic_quiet()
        if self.closed:
            return
        if cancel_turn:
            await self._cancel_turn()
        else:
            # socket dropped: stop speaking but let the reply finish so it is persisted
            self._muted = True
            if self._speaker is not None and not self._speaker.done():
                self._speaker.cancel()
        await self.stop_interpreting()
        self._cancel_follow_up()
        # what the user just asked over a reply is still answered and saved, like a request that got one step further
        asked = self._judging.task if self._judging is not None and not cancel_turn and not self._approvals else None
        for t in list(self._side):
            if t is not asked:
                t.cancel()
        await self.set_state("idle")
        self._close_wake()
        self.closed = True

    # ------------------------------------------------------------------ the microphone indicator (#170)
    def _mic_heard(self) -> None:
        """An audio frame arrived, so the client's microphone is live."""
        self._mic_last = time.monotonic()
        if self._mic_live:
            return
        self._mic_live = True
        self.service.mic_on(self)
        self._mic_watch = asyncio.get_running_loop().create_task(self._mic_idle(), name=f"voice-mic:{self.session_id}")
        self.service.track(self._mic_watch)

    async def _mic_idle(self) -> None:
        while True:
            wait = self._mic_last + MIC_IDLE_S - time.monotonic()
            if wait <= 0:
                break
            await asyncio.sleep(wait)
        self._mic_watch = None
        self._mic_quiet()

    def _mic_quiet(self) -> None:
        """No more audio: the microphone is off (or no longer heard by Sentient)."""
        watch, self._mic_watch = self._mic_watch, None
        if watch is not None and not watch.done() and watch is not asyncio.current_task():
            watch.cancel()
        if self._mic_live:
            self._mic_live = False
            self.service.mic_off(self)

    @property
    def mic_live(self) -> bool:
        return self._mic_live

    async def stop_mic(self) -> bool:
        """Turn off from the indicator: tell the client, end the session and close its socket. The reply in
        progress still finishes and is saved, as when a socket drops."""
        await self.send({"type": "error", "code": "mic_stopped", "recoverable": False,
                         "message": "The microphone was turned off in Sentient.", "session_id": self.session_id})  # fmt: skip
        await self.service.close_session(self, cancel_turn=False)
        if self._abort is not None:
            try:
                await self._abort("mic_stopped")
            except Exception as exc:
                log.debug("voice socket close failed: %s", exc)
        return True
