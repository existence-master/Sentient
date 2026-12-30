from __future__ import annotations


class SpeechError(RuntimeError):
    """Something about the speech pack went wrong. The message can be shown to the user as it is."""


class SpeechCancelled(SpeechError):
    """The user stopped the download."""


class SpeechRequestError(SpeechError):
    """The program answered, and the answer was an error (an unreadable sound file, a damaged model)."""

    def __init__(self, message: str, kind: str = "", module: str = ""):
        super().__init__(message)
        self.kind = kind
        self.module = module
