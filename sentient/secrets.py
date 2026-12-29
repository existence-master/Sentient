"""API keys and tokens.

Order of lookup for a provider key:
1. OS keychain entry ``<service>/<provider>`` (Windows Credential Manager, macOS Keychain, libsecret).
2. The environment variable named in ``models.providers.<provider>.api_key_env``.

Nothing is ever written to config.yaml.

The keychain is per data folder (issue #302). The default data folder (``~/.sentient``, used when ``SENTIENT_HOME``
is unset or points at it) uses the service ``sentient``, the names Sentient always used, so existing sign-ins keep
working. Any other ``SENTIENT_HOME`` (a test or demo profile) uses its own service ``sentient-<12 hex>``, a hash of
the resolved folder, so it never reads, overwrites or deletes the default folder's sign-ins. Entry names (and the
``<name>:1``, ``<name>:2``... chunks of long values) are the same in every namespace.
``SENTIENT_KEYCHAIN_NAMESPACE`` overrides the choice: ``default`` shares the default folder's entries (for a
deliberate real test), any other word gives the service ``sentient-<word>``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path

from sentient import paths

SERVICE = "sentient"  # the default data folder's service (also every entry before #302)
ENV_NAMESPACE = "SENTIENT_KEYCHAIN_NAMESPACE"
DEFAULT_NAMESPACE = "default"
# Windows Credential Manager holds about 1280 characters per entry.
CHUNK = 1000
MAX_CHUNKS = 32


def _norm(path: Path) -> str:
    # realpath also resolves the existing part of a missing path, so the result is the same before and after the
    # folder is created (and Windows 8.3 short names are expanded); normcase makes C:\Users and c:\users equal.
    return os.path.normcase(os.path.realpath(path.expanduser()))


def is_default_home(home: Path | None = None) -> bool:
    """Whether ``home`` (default: the current data folder) is the default one, ``~/.sentient``."""
    return _norm(home or paths.home()) == _norm(Path.home() / ".sentient")


def namespace(home: Path | None = None) -> str:
    """``default`` for the default data folder (or the override ``default``), else the namespace's id."""
    raw = os.environ.get(ENV_NAMESPACE, "").strip()
    if raw:
        if raw.lower() == DEFAULT_NAMESPACE:
            return DEFAULT_NAMESPACE  # only the exact word shares the default folder's entries
        cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-.")[:40].lower()
        if not cleaned or cleaned == DEFAULT_NAMESPACE:  # e.g. "---" or "default!": still a namespace of its own
            cleaned = "x" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        return cleaned
    if is_default_home(home):
        return DEFAULT_NAMESPACE
    return hashlib.sha256(_norm(home or paths.home()).encode("utf-8")).hexdigest()[:12]


def service(home: Path | None = None) -> str:
    """The keychain service this data folder's entries live under: ``sentient`` or ``sentient-<namespace>``."""
    ns = namespace(home)
    return SERVICE if ns == DEFAULT_NAMESPACE else f"{SERVICE}-{ns}"


def describe() -> str:
    """One log line saying where this data folder's secrets live (never a value)."""
    svc = service()
    if svc == SERVICE:
        how = "set by " + ENV_NAMESPACE if os.environ.get(ENV_NAMESPACE, "").strip() else "the default data folder"
        return f"keychain service '{svc}' ({how}: shared with ~/.sentient)"
    return f"keychain service '{svc}' (only this data folder's secrets)"


def _keyring():
    try:
        import keyring

        return keyring
    except Exception:  # pragma: no cover - keyring missing/unusable backend
        return None


# Values this process has read from or written to the keychain (#178). Logs and tool errors have them replaced.
_MIN_REDACT = 8  # shorter values would blank out ordinary words
_known: set[str] = set()
REDACTED = "<secret>"


def remember(value: str | None) -> None:
    """Note a secret value so ``redact`` can hide it from logs and tool errors."""
    if value and len(value) >= _MIN_REDACT:
        _known.add(value)


# The fields of a saved login that hold a secret. The rest is ordinary text: an OAuth record also says
# ``client_name: Sentient`` and ``grant_types: [refresh_token]``, and hiding those would garble every log line.
_SECRET_FIELD = re.compile(
    r"token|secret|passw|passphrase|credential|cookie|bearer|authorization|(?:^|[_-])(?:auth|key|pat|pwd)$|api_?key", re.I)
_PLAIN_FIELD = re.compile(r"endpoint|token_type|methods?(?:_|$)|metadata|server|supported|expires|_ur[il]s?$", re.I)


def remember_fields(data: object, field: str = "") -> None:
    """Note the secret values inside a JSON credential, so a single token is hidden too (not just the whole blob)."""
    if isinstance(data, dict):
        for name, item in data.items():
            remember_fields(item, str(name))
    elif isinstance(data, (list, tuple)):
        for item in data:
            remember_fields(item, field)
    elif isinstance(data, str) and _SECRET_FIELD.search(field) and not _PLAIN_FIELD.search(field):
        remember(data)
        scheme, _, rest = data.partition(" ")
        if scheme.lower() in ("bearer", "basic", "token"):  # an Authorization header: the token on its own too
            remember(rest.strip())


def redact(text: str) -> str:
    """``text`` with every known secret value replaced by ``<secret>`` (longest first)."""
    for value in sorted(_known, key=len, reverse=True):
        if value in text:
            text = text.replace(value, REDACTED)
    return text


class RedactSecrets(logging.Filter):
    """A log filter that hides known secret values in the message and its arguments."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not _known:
            return True
        try:
            message = record.getMessage()
        except Exception:  # arguments that don't fit the message: logging would print them raw to stderr, so drop them
            message, record.msg, record.args = "", f"{redact(str(record.msg))} (this log message could not be formatted)", ()
        hidden = redact(message)
        if hidden != message:
            record.msg, record.args = hidden, ()
        if record.exc_info:  # the traceback is formatted later: format it now so it can be cleaned too
            record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        return True


def install_log_redaction() -> None:
    """Put the filter on every handler of the root logger (a filter on a logger skips child loggers' records)."""
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, RedactSecrets) for f in handler.filters):
            handler.addFilter(RedactSecrets())


def get_secret(name: str, env_var: str | None = None) -> str | None:
    kr = _keyring()
    if kr is not None:
        try:
            value = kr.get_password(service(), name)
            if value:
                remember(value)
                return value
        except Exception:
            pass
    if env_var:
        value = os.environ.get(env_var) or None
        remember(value)
        return value
    return None


def set_secret(name: str, value: str) -> bool:
    kr = _keyring()
    if kr is None:
        return False
    remember(value)
    try:
        kr.set_password(service(), name, value)
        return True
    except Exception:
        return False


def delete_secret(name: str) -> bool:
    kr = _keyring()
    if kr is None:
        return False
    try:
        kr.delete_password(service(), name)
        return True
    except Exception:
        return False


# JSON values too long for one keychain entry (OAuth tokens) are split over ``<name>:1``, ``<name>:2``...
def save_json(name: str, data: dict) -> bool:
    remember_fields(data)
    raw = json.dumps(data, separators=(",", ":"))
    parts = [raw[i : i + CHUNK] for i in range(0, len(raw), CHUNK)] or [""]
    if len(parts) > MAX_CHUNKS:
        return False
    ok = set_secret(name, f"{len(parts)}\n{parts[0]}")
    for i, part in enumerate(parts[1:], 1):
        ok = set_secret(f"{name}:{i}", part) and ok
    for i in range(len(parts), MAX_CHUNKS):
        if not get_secret(f"{name}:{i}"):
            break
        delete_secret(f"{name}:{i}")
    return ok


def load_json(name: str) -> dict | None:
    head = get_secret(name)
    if not head:
        return None
    count, _, first = head.partition("\n")
    if not count.isdigit():
        return None
    parts = [first]
    for i in range(1, min(int(count), MAX_CHUNKS)):
        part = get_secret(f"{name}:{i}")
        if part is None:
            return None
        parts.append(part)
    try:
        data = json.loads("".join(parts))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    remember_fields(data)
    return data


def delete_json(name: str) -> None:
    head = get_secret(name) or ""
    count = head.partition("\n")[0]
    delete_secret(name)
    for i in range(1, min(int(count) if count.isdigit() else 1, MAX_CHUNKS)):
        delete_secret(f"{name}:{i}")
