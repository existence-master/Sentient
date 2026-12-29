"""Listening and speaking on this computer in the installed app: the speech pack (#605, ADR 0037).

The installer leaves the speech libraries out. The **speech pack** is a separate download holding a second small
program, ``sentient-speech``, with those libraries and a speech model:

- ``pack``: downloads the pack this version was built with, checks it, unpacks it, removes it.
- ``process``: starts the program when it is needed, talks to it over stdin/stdout, stops it when idle.
- ``worker``: the program's own side. ``protocol``: the frames both sides exchange.
- ``engines``: the few lines around faster-whisper and Kokoro that are shared with running from source.
- ``models``: the model files, each with a pinned address, size and SHA-256.

This package stays light on purpose: the program is frozen from it, so nothing here may import the rest of Sentient
(``sentient.voice`` pulls in the whole engine). The providers the voice service uses are in ``sentient.voice.program``.
"""
