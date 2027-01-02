"""SMS channel: text Sentient from any phone, through the user's own Twilio number (#107).

Like Telegram, it asks for new messages over HTTPS, so it needs no webhook and no public URL.

A sender's number can be faked in SMS. Two things follow from that:

- A text never approves anything. Requests that need an OK say so, and are answered in the app.
- Every chat counts as having read outside content (ADR 0018), so an "Always allow" answer given earlier doesn't let
  a text send something without a new OK.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from sentient.agent import preview as previews
from sentient.channels.base import (
    Button,
    Channel,
    ChannelError,
    Incoming,
    humanize_tool,
    parse_command,
)
from sentient.channels.formatting import html_to_plain, markdown_to_telegram_html, split_markdown
from sentient.llm.events import ApprovalRequest

log = logging.getLogger(__name__)

API = "https://api.twilio.com"
# A test double on this computer. Unset in normal use.
API_ENV = "SENTIENT_TWILIO_API"
SMS_LIMIT = 1600  # the longest text Twilio accepts
POLL_SECONDS = 5.0
PAGE_SIZE = 100  # newest first, so new texts are on the first page
KEEP_SEEN = 500  # ids of texts already read: more than one page, as a text Twilio's list leaves out once comes back

SID_RE = re.compile(r"^AC[0-9a-f]{32}$", re.I)
AUTH_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$", re.I)
NUMBER_RE = re.compile(r"^\+[1-9][0-9]{6,14}$")
PAIR_RE = re.compile(r"^/pair\s+[0-9]{6}$", re.I)
# Twilio blocks texts to a number that sent one of these, so an answer would only fail
OPT_OUT = {"STOP", "STOPALL", "UNSUBSCRIBE", "CANCEL", "END", "QUIT"}
OPTED_OUT = 21610

IN_APP = "Texts can be faked, so please answer this in the Sentient app."
_BUTTON_HINT_RE = re.compile(r"\n+_Tap a button, or reply to this message with [^\n]*_\s*$")

INSTRUCTIONS = """\
**What you need:** a paid Twilio account and a Twilio phone number that can send and receive texts. Your computer must \
be on with Sentient running for it to answer.

**What it costs:** Twilio charges you for the number and for every text, in both directions. A long reply counts as \
several texts.

1. Sign in at https://console.twilio.com and buy a phone number with **SMS**, if you don't have one.
2. To text US phones, register the number first. Twilio calls this **A2P 10DLC**, or **toll-free verification** for a
   toll-free number. US carriers block texts from numbers that aren't registered.
3. On the Console's home page, copy your **Account SID** and **Auth Token**.
4. Paste them below with your Twilio number, for example `+15550100123`, and click **Connect**.
5. Click **Pair a chat**. Sentient shows a 6-digit code that works for 10 minutes.
6. From your own phone, text `/pair` and the code to your Twilio number, for example `/pair 123456`.

Now text that number to talk to Sentient. Only phones you paired get an answer.

**Approving things:** the sender of a text can be faked, so a text can't approve anything. When Sentient needs your \
OK, it tells you, and you answer in the app.

**Good to know:** texting just `STOP` makes Twilio block every text from Sentient until you text `START`. To stop a \
reply, send `/stop`. If Twilio also sends answers of its own, remove the address under "A message comes in" in the \
number's settings.

**Keep the Auth Token private.** Anyone who has it can use your Twilio account. If it leaks, make a new one in the \
Twilio Console and connect again here.
"""


def api_base() -> str:
    """Where API calls go: ``SENTIENT_TWILIO_API`` when it is an http(s) address, else Twilio's own."""
    custom = os.environ.get(API_ENV, "").strip().rstrip("/")
    return custom if custom.startswith(("http://", "https://")) else API


class TwilioError(Exception):
    def __init__(self, status: int, message: str, code: int = 0):
        super().__init__(message)
        self.status = status
        self.code = code  # Twilio's own error number, for example 21610


class SmsChannel(Channel):
    id = "sms"
    display_name = "SMS"
    secret_name = "channel_sms_twilio"
    message_limit = SMS_LIMIT
    status_lines = False  # every text costs money
    choice_hint = "send an option's number"
    setup_fields = [
        {
            "key": "account_sid", "label": "Account SID", "secret": False, "required": True,
            "help": "On the home page of the Twilio Console.", "placeholder": "AC...",
        },
        {
            "key": "auth_token", "label": "Auth Token", "secret": True, "required": True,
            "help": "Next to the Account SID.",
        },
        {
            "key": "phone_number", "label": "Twilio phone number", "secret": False, "required": True,
            "help": "The number you bought from Twilio, with its country code.", "placeholder": "+15550100123",
        },
    ]
    instructions_md = INSTRUCTIONS

    def __init__(self, service):
        super().__init__(service)
        self.http: httpx.AsyncClient | None = None
        self._before: list[str] = []  # texts that were there when the number was connected
        self._last_sent: dict[str, str] = {}  # chat -> id of the last text sent to it

    @property
    def cfg(self):
        # a text can't be edited, so a reply is always sent whole
        return super().cfg.model_copy(update={"stream_edits": False})

    # ------------------------------------------------------------------ HTTP
    def _account(self, token: str | None = None) -> dict[str, str]:
        """``{sid, auth_token, number}``, kept in the keychain as one JSON text."""
        token = token or self.token
        if not token:
            raise ChannelError("SMS isn't connected.", 409)
        return json.loads(token)

    @staticmethod
    def _client() -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=15.0), headers={"User-Agent": "Sentient"})

    async def open(self) -> None:
        if self.http is None:
            self.http = self._client()

    async def close(self) -> None:
        if self.http is not None:
            http, self.http = self.http, None
            await http.aclose()

    def redact(self, text: str) -> str:
        if self.token:
            text = text.replace(self._account()["auth_token"], "<token>")
        return super().redact(text)

    async def call(self, method: str, resource: str, *, token: str | None = None, **kwargs: Any) -> dict:
        account = self._account(token)
        url = f"{api_base()}/2010-04-01/Accounts/{account['sid']}/{resource}.json"
        http = self.http or self._client()
        try:
            r = await http.request(method, url, auth=(account["sid"], account["auth_token"]), **kwargs)
        except httpx.HTTPError as exc:
            raise TwilioError(0, f"can't reach Twilio ({type(exc).__name__})") from None
        finally:
            if http is not self.http:
                await http.aclose()
        try:
            data = r.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise TwilioError(r.status_code, f"unexpected response (HTTP {r.status_code})")
        if r.status_code >= 400:
            raise TwilioError(r.status_code, str(data.get("message") or f"HTTP {r.status_code}"), int(data.get("code") or 0))
        return data

    async def _inbox(self, token: str | None = None) -> list[dict]:
        """Texts received since yesterday, newest first."""
        since = (datetime.now(UTC) - timedelta(days=1)).date().isoformat()
        params = {"To": self._account(token)["number"], "DateSent>": since, "PageSize": PAGE_SIZE}
        data = await self.call("GET", "Messages", token=token, params=params)
        return [m for m in data.get("messages") or [] if m.get("direction") == "inbound" and m.get("status") == "received"]

    # ------------------------------------------------------------------ connect
    async def validate(self, fields: dict[str, Any]) -> tuple[str, str]:
        sid = str(fields.get("account_sid") or "").strip()
        auth_token = str(fields.get("auth_token") or "").strip()
        number = re.sub(r"[\s().-]", "", str(fields.get("phone_number") or ""))
        if not SID_RE.match(sid):
            raise ChannelError("That doesn't look like a Twilio Account SID. It starts with AC and has 34 characters.")
        if not AUTH_TOKEN_RE.match(auth_token):
            raise ChannelError("That doesn't look like a Twilio Auth Token. Copy it from the home page of the Twilio Console.")
        if not NUMBER_RE.match(number):
            raise ChannelError("Enter your Twilio number with its country code, for example +15550100123.")
        token = json.dumps({"sid": sid, "auth_token": auth_token, "number": number})
        try:
            await self._check_number(token)
            self._before = [m["sid"] for m in await self._inbox(token)]
        except TwilioError as exc:
            if exc.status in (401, 403, 404):
                raise ChannelError(
                    "Twilio didn't accept that Account SID and Auth Token. Copy both again from the Twilio Console."
                ) from None
            raise ChannelError(f"Couldn't check the account with Twilio: {exc}") from None
        return token, number

    async def _check_number(self, token: str | None = None) -> None:
        number = self._account(token)["number"]
        found = await self.call("GET", "IncomingPhoneNumbers", token=token, params={"PhoneNumber": number})
        mine = next((n for n in found.get("incoming_phone_numbers") or [] if n.get("phone_number") == number), None)
        if mine is None:
            raise ChannelError(f"{number} isn't a number in that Twilio account.")
        if not (mine.get("capabilities") or {}).get("sms"):
            raise ChannelError(f"{number} can't send or receive texts. Pick a Twilio number with SMS.")

    async def check(self) -> None:
        await self._check_number()

    def pairing_instructions(self, code: str, account_label: str | None) -> str:
        return f"From your own phone, text this to {account_label or 'your Twilio number'}: /pair {code}"

    # ------------------------------------------------------------------ receive loop
    async def run(self) -> None:
        cursor = (await self.service.store.state(self.id)).get("cursor")
        seen: list[str] = json.loads(cursor) if cursor else self._before
        backoff = POLL_SECONDS
        failures = 0
        ready = False
        while True:
            try:
                inbox = await self._inbox()
                if failures or not ready:
                    failures, backoff, ready = 0, POLL_SECONDS, True
                    await self.service.set_status(self.id, "connected", error=None)
                new = [m for m in inbox if m["sid"] not in seen]
                for message in reversed(new):  # oldest first
                    self.dispatch(message)
                if new or not cursor:
                    seen = [*seen, *(m["sid"] for m in reversed(new))][-KEEP_SEEN:]
                    cursor = json.dumps(seen)
                    await self.service.store.set_state(self.id, cursor=cursor)
                await self.sleep(POLL_SECONDS)
                continue
            except asyncio.CancelledError:
                raise
            except TwilioError as exc:
                if exc.status == 401:
                    await self.service.set_status(
                        self.id, "error",
                        error="Twilio rejected the Auth Token (it may have been changed in the Twilio Console). "
                        "Connect again with the new one.",
                    )
                    return
                error = ("Can't reach Twilio. Check your internet connection." if exc.status == 0
                         else f"Twilio error: {self.redact(str(exc))}")
            except Exception as exc:
                error = f"Receiving texts failed: {self.redact(str(exc))}"
                log.warning("sms polling failed: %s", self.redact(repr(exc)))
            failures += 1
            if failures >= 3:
                await self.service.set_status(self.id, "error", error=error)
            await self.sleep(backoff)
            backoff = min(backoff * 2, 60.0)

    def dispatch(self, message: dict) -> None:
        self.spawn(self._receive(message))

    async def _receive(self, message: dict) -> None:
        number, text = str(message.get("from") or ""), str(message.get("body") or "").strip()
        if not number or text.upper() in OPT_OUT:
            return
        if await self.service.store.chat(self.id, number) is None and not (
            PAIR_RE.match(text) and await self.service.store.code_waiting(self.id)
        ):
            return  # a stranger: an answer would cost the user money
        if parse_command(text)[0] == "resume":  # lifting "Stop everything" is for the user, not for a faked text
            await self.reply(number, "Texts can be faked, so please press Resume in the Sentient app.")
            return
        if int(message.get("num_media") or 0):
            await self.reply(number, "I can only read text here, so I didn't open what you attached.")
            if not text:
                return
        await self.handle_incoming(Incoming(chat_id=number, label=number, text=text, reply_to=await self._asked(number)))

    async def _asked(self, number: str) -> str | None:
        """The last text sent to this phone, when it was a task's question that still waits. Texts have no "reply to",
        so the next one is the answer. Never an approval: only the app answers those."""
        last = self._last_sent.get(number)
        asked = await self.service.store.question_for(self.id, number, last) if last else None
        waiting = await self.service._waiting_question(asked["run_id"]) if asked else None
        return last if waiting and waiting.get("kind") != "approval" else None

    async def run_reply(self, chat_id: str, text: str, attachments: list[str], *, voice_in: bool = False) -> None:
        chat = await self.service.store.chat(self.id, chat_id)
        if chat is not None and self.app.agent is not None:
            await self.app.agent.mark_text_chat(await self.ensure_session(chat))
        await super().run_reply(chat_id, text, attachments, voice_in=voice_in)

    async def _trust_command(self, rt, chat: dict, arg: str) -> None:
        await self.reply(str(chat["chat_id"]), "Texts can be faked, so Sentient always checks with you in the app before "
                                               "sending anything from this chat.")

    def help_text(self, chat: dict | None) -> str:
        return (
            f"{self.app.config.assistant.name} on SMS. Text me and I'll reply here.\n"
            "/new - start a fresh chat\n/stop - stop the reply\n/stopall - stop everything\n"
            "/model - switch models\n/scope - which memories to use\n"
            "When I need your OK, answer in the Sentient app."
        )

    # ------------------------------------------------------------------ sending
    def render(self, md: str) -> list[str]:
        return [t for piece in split_markdown(md, SMS_LIMIT - 200)
                for t in _cut(html_to_plain(markdown_to_telegram_html(piece)).strip())]

    async def send_markdown(
        self, chat_id: str, md: str, buttons: list[list[Button]] | None = None, reply_to: str | None = None,
        thread: bool = False,
    ) -> list[str]:
        """Options become a numbered list when a text may pick one, else a note to answer in the app."""
        md = md.replace("Tap an option, or reply to this message with your answer.", "Reply with a number or your own answer.")
        md = md.replace("Reply to this message with your answer.", "Reply with your answer.")
        md = md.replace("Send /resume or press Resume in Sentient.", "Press Resume in the Sentient app to go on.")
        if buttons:
            options = [b for row in buttons for b in row]
            numbered = "\n".join(f"{i}. {b.label}" for i, b in enumerate(options, 1))
            kind = options[0].data.split(":", 1)[0]
            if kind == "tq":  # a task's question
                md += f"\n\n{numbered}"
            elif kind == "mp":  # /model
                md += f"\n\nSend /model and a number:\n{numbered}"
            else:
                md = f"{_BUTTON_HINT_RE.sub('', md)}\n\n{IN_APP}"
        return await super().send_markdown(chat_id, md, None, reply_to, thread)

    async def send_approval(self, chat_id: str, event: ApprovalRequest) -> str | None:
        what = previews.TITLES.get((event.preview or {}).get("kind")) or humanize_tool(event.name)
        target = f" ({event.target})" if event.target else ""
        await self.reply(chat_id, f"I need your OK for this: {what}{target}. {IN_APP}")
        return None  # nothing in this chat can answer it

    async def send_chunk(
        self, chat_id: str, chunk: str, buttons: list[list[Button]] | None = None, reply_to: str | None = None
    ) -> str:
        # SmartEncoded: a curly quote or long dash would more than double what the text costs
        data = {"To": chat_id, "From": self._account()["number"], "Body": chunk, "SmartEncoded": "true"}
        for attempt in range(3):
            try:
                sent = await self.call("POST", "Messages", data=data)
                break
            except TwilioError as exc:
                if exc.code == OPTED_OUT:
                    raise ChannelError("This phone texted STOP, so Twilio blocks texts to it. Text START to your Twilio "
                                       "number to get them again.") from None
                if exc.status != 429 or attempt == 2:
                    raise
                await self.sleep(2.0 ** attempt)
        self._last_sent[str(chat_id)] = str(sent["sid"])
        return str(sent["sid"])

    # a text that was sent can't be changed or removed
    async def settle_buttons(self, chat_id: str, message_id: str, outcome: str) -> None:
        return None

    async def edit_chunk(self, chat_id: str, message_id: str, chunk: str, buttons: list[list[Button]] | None = None) -> None:
        return None

    async def delete_message(self, chat_id: str, message_id: str) -> None:
        return None

    async def clear_buttons(self, chat_id: str, message_id: str) -> None:
        return None


def _cut(text: str) -> list[str]:
    """Rendering can make a piece a little longer (list marks, link addresses): never send more than Twilio takes."""
    return [text[i:i + SMS_LIMIT] for i in range(0, len(text), SMS_LIMIT)]
