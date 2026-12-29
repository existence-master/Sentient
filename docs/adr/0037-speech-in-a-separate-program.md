# 0037. Run speech in a separate program, downloaded as a pack

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

The installer leaves out the speech recogniser and the Kokoro voice because their libraries are large, so in the
installed app listening needed a cloud service, and dictation and the wake word did nothing (#605). A local-first
assistant should hear you on your own computer. The libraries are native code that can end a process instead of
raising an error, they keep hundreds of megabytes in memory, and an installed app has no Python to install them into.

## Decision

- **A second program, `sentient-speech`,** holds faster-whisper, CTranslate2, onnxruntime and Kokoro, and none of
  Sentient but `sentient/speech`. The engine starts it when somebody talks and exchanges small framed messages with it
  over stdin and stdout. There is no network port. It gets a short list of system variables, so no key and no gateway
  token, and is told the folder of each model, so it never looks for one online.
- **It may fail alone.** When it crashes or hangs, the request ends with a plain sentence and the next one starts it
  again; after three crashes in a row it rests for a minute. It ends with the engine, and after ten idle minutes, to
  give its memory back.
- **It comes as a speech pack:** a release file beside the installers, with the program and the `base` speech model.
  The release workflow builds and checks it before the engine and puts its name, size and SHA-256 into the engine. The
  engine downloads only that file, only from its own version's GitHub release over https, and only when the user
  presses Download. It checks the SHA-256 before opening the file, refuses links and names that lead out of the folder,
  and moves the finished folder into place in one step.
- **A pack belongs to one version.** After an update the old one is never started. It is deleted, and the matching one
  is offered.
- **Other models are pinned** in `sentient/speech/models.py`: a fixed revision, size and SHA-256 for each file.
- **Nothing falls back to the cloud.** Without the pack, or with a broken one, Sentient says so. Only the user can
  choose a cloud service.
- **From source nothing changes:** the same providers run the libraries in the engine's process.

## Consequences

The installer stays as small as it was, and the installed app listens with Local only on and the network off. This is
an exception to "one process", like the script program (#602) and for the same reason. Each update asks for the whole
pack again, including the speech model that rarely changes. The build for each system takes longer, and depends on
Hugging Face and GitHub to serve the pinned models. The pack uses the processor only: a graphics card would need
libraries several times its size. The openWakeWord detector isn't in it; the default wake word is. Until the
installers are signed the pack isn't either: the engine trusts it because of the SHA-256 it was built with, which is
as good as the installer the engine came in.

## Alternatives considered

Putting the libraries in the installer: every download would grow by the whole pack, for people who never talk too.
Loading them into the engine from a folder: a crash would take the engine down, and frozen programs can't reliably
load compiled packages they weren't built with. Installing Python packages on the user's computer: needs a Python,
and hundreds of files from PyPI instead of one that we checked. A local web server in the program: another open port to
protect. Signing packs with our own key instead of putting the SHA-256 in: a key to guard, and it would allow any
signed pack, not only the matching one. Downloading the model separately to save it on updates: two downloads that can
each fail, for a file that is about half of the pack; it can still be done later.
