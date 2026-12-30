"""Entry point of ``sentient-speech``, the program inside the speech pack (issue #605, ADR 0037).

The installer leaves the speech libraries out. This program holds them, as a separate download: the engine starts it
when somebody talks or listens and exchanges small framed messages with it over stdin and stdout. All of it is in
``sentient/speech/worker.py``; nothing else of Sentient is frozen into it.
"""

from __future__ import annotations

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()

    from sentient.speech.worker import main

    main()
