"""Waiting for a model that can't be reached (#669).

A task or a background helper that loses the internet, or its local model, waits and makes the same model call again,
instead of ending with "couldn't reach ...". Only the model call is made again, never a tool call: those ran before it
and their results are in the transcript. Which errors are worth waiting for is decided in ``llm/errors.py``."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from sentient.llm.provider import ProviderError

log = logging.getLogger(__name__)

PAUSES_S = (5, 10, 20, 40, 60, 120, 300)  # then every 5 minutes
BUSY_MAX_S = 30 * 60.0  # a provider with trouble of its own: after this it is more than a hiccup
SLICE_S = 1.0  # how soon a pause or stop is noticed
sleep = asyncio.sleep  # its own name, so a test can make time pass


@dataclass
class Patience:
    """One per run. ``tell(text)`` adds a line to its log; ``waited(seconds)`` moves its clocks, for time spent waiting
    is not time spent working; ``stop()`` is asked every second."""

    max_s: float
    tell: Callable[[str], Awaitable[None]]
    waited: Callable[[float], Awaitable[None]]
    stop: Callable[[], bool] = lambda: False
    _since: float | None = field(default=None, repr=False)
    _tries: int = field(default=0, repr=False)

    async def helps(self, exc: ProviderError) -> bool:
        """Wait for one pause. False when waiting doesn't help with this error, or has taken too long."""
        if not exc.wait or self.max_s <= 0:
            return False
        now = time.monotonic()
        if self._since is None:
            self._since = now
            log.warning("waiting for %s: %s", exc.waits_for, exc)
            await self.tell(f"Waiting for {exc.waits_for}. I'll carry on from here when it answers again.")
        left = self._since + (self.max_s if exc.wait == "away" else min(self.max_s, BUSY_MAX_S)) - now
        if left <= 0:
            log.warning("gave up waiting for %s", exc.waits_for)
            self._since, self._tries = None, 0
            return False
        until = now + min(PAUSES_S[min(self._tries, len(PAUSES_S) - 1)], left)
        self._tries += 1
        while (now := time.monotonic()) < until and not self.stop():
            await sleep(min(SLICE_S, until - now))
            await self.waited(time.monotonic() - now)
        return True

    async def answered(self) -> None:
        """The model answered: the next time it goes away is a new wait."""
        if self._since is not None:
            log.info("the model answers again after %.0f s", time.monotonic() - self._since)
            self._since, self._tries = None, 0
            await self.tell("The model answers again. Carrying on.")
