"""Mask key-shaped secrets wherever memory text leaves the store for an agent or model.

Switch: ``SEVERIAN_MASK_SECRETS`` (off by default).  One rule, rules only, no model and no network.
The canonical row, raw evidence, indexes, exports/snapshots, audit log and operator CLI commands that
print stored text directly are deliberately left unmasked (``severian search`` shares the service call,
so the switch masks it); masking happens only at the boundary where text is handed to an agent or a
model.  ``mask_secrets`` is idempotent and replaces every selected match with :data:`PLACEHOLDER`.
"""
from __future__ import annotations

import base64
import os
import re
from collections.abc import Mapping

SECRET_MASK_SWITCH = "SEVERIAN_MASK_SECRETS"
PLACEHOLDER = "[key hidden]"
_TRUE = frozenset({"1", "true", "yes", "on"})


def secret_masking_enabled(env: Mapping[str, str] | None = None) -> bool:
    """``SEVERIAN_MASK_SECRETS=1`` (or true/yes/on): mask keys at the output/model boundary."""
    values = os.environ if env is None else env
    return values.get(SECRET_MASK_SWITCH, "").strip().lower() in _TRUE


# High-certainty key shapes only, in one compiled pattern.  More specific shapes come before
# generic ones at the same position; a private-key block is one match so inner text cannot leak
# through a shorter pattern.  A block with no END line (truncated paste) is masked to the end of the text.
_SK_TAIL = r"(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{20,}"


def _tail(minimum: int) -> str:
    """Token body of at least ``minimum`` characters holding at least one letter and one digit."""
    return rf"(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{{{minimum},}}"


_MASTER = re.compile(
    r"(?s:(?P<private_key>-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)))"
    r"|(?P<jwt>(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-]))"
    r"|(?P<discord>(?<![A-Za-z0-9_-])[MNO][A-Za-z0-9]{22,26}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,45}(?![A-Za-z0-9_-]))"
    r"|(?i:(?<![A-Za-z])bearer\s+(?P<bearer>(?=[A-Za-z0-9._~+/=-]*[A-Za-z])(?=[A-Za-z0-9._~+/=-]*\d)[A-Za-z0-9._~+/=-]{16,}))"
    rf"|(?P<sk_proj>(?<![A-Za-z0-9_-])sk-proj-{_SK_TAIL})"
    rf"|(?P<sk_ant>(?<![A-Za-z0-9_-])sk-ant-{_SK_TAIL})"
    rf"|(?P<sk_or>(?<![A-Za-z0-9_-])sk-or-{_SK_TAIL})"
    rf"|(?P<sk>(?<![A-Za-z0-9_-])sk-(?!(?:proj|ant|or)-){_SK_TAIL})"
    r"|(?P<github>(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9_]))"
    r"|(?P<aws>(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9]))"
    r"|(?P<google>(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{30,})"
    r"|(?P<slack>(?<![A-Za-z0-9])xox[A-Za-z]-[A-Za-z0-9-]{10,})"
    r"|(?P<hf>(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9_]))"
    r"|(?P<gitlab>(?<![A-Za-z0-9_-])glpat-[A-Za-z0-9_-]{20,})"
    r"|(?P<npm>(?<![A-Za-z0-9_])npm_[A-Za-z0-9]{20,}(?![A-Za-z0-9_]))"
    r"|(?P<pypi>(?<![A-Za-z0-9_-])pypi-AgEI[A-Za-z0-9_-]{20,})"
    rf"|(?P<tvly>(?<![A-Za-z0-9_-])tvly-{_tail(30)})"
    rf"|(?P<nvapi>(?<![A-Za-z0-9_-])nvapi-{_tail(40)})"
    rf"|(?P<msy>(?<![A-Za-z0-9_-])msy_{_tail(24)})"
    rf"|(?P<pio>(?<![A-Za-z0-9_-])pio_{_tail(40)})"
    rf"|(?P<cfut>(?<![A-Za-z0-9_-])cfut_{_tail(32)})"
    rf"|(?P<cfk>(?<![A-Za-z0-9_-])cfk_{_tail(32)})"
    rf"|(?P<gocspx>(?<![A-Za-z0-9_-])GOCSPX-{_tail(20)})"
)
_LABELS = {
    "private_key": "private-key",
    "jwt": "jwt",
    "discord": "discord",
    "bearer": "bearer",
    "sk_proj": "sk-proj",
    "sk_ant": "sk-ant",
    "sk_or": "sk-or",
    "sk": "sk",
    "github": "github",
    "aws": "aws",
    "google": "google",
    "slack": "slack",
    "hf": "hf",
    "gitlab": "gitlab",
    "npm": "npm",
    "pypi": "pypi",
    "tvly": "tvly",
    "nvapi": "nvapi",
    "msy": "msy",
    "pio": "pio",
    "cfut": "cfut",
    "cfk": "cfk",
    "gocspx": "gocspx",
}


_FAST_MARKERS = (
    "github_pat_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_",
    "AKIA", "AIza", "xox", "hf_", "glpat-", "npm_", "pypi-AgEI",
    "tvly-", "nvapi-", "msy_", "pio_", "cfut_", "cfk_", "GOCSPX-",
    "eyJ", "PRIVATE KEY",
)
_BEARER_PROBE = re.compile(r"(?i)bearer\s")
_ALLOWED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")


def _has_discord(text: str) -> bool:
    """Cheap structural check for <20-30 allowed>.<6 allowed>.<27-45 allowed> (false positives go to regex)."""
    dot = text.find(".")
    while dot >= 0:
        second = dot + 7
        if second + 27 < len(text) and text[second] == ".":
            if (
                dot >= 20
                and all(char in _ALLOWED for char in text[dot - 20 : dot])
                and all(char in _ALLOWED for char in text[dot + 1 : second])
                and all(char in _ALLOWED for char in text[second + 1 : second + 28])
            ):
                return True
        dot = text.find(".", dot + 1)
    return False


def _could_be_secret(text: str) -> bool:
    """Plain-substring prefilter: ordinary memory text pays microseconds, not a regex scan."""
    for marker in _FAST_MARKERS:
        if marker in text:
            return True
    if _BEARER_PROBE.search(text):
        return True
    start = 0
    while True:
        found = text.find("sk-", start)
        if found < 0:
            break
        if found == 0 or text[found - 1] not in _ALLOWED:
            tail = found + 3
            length = 0
            while tail + length < len(text) and text[tail + length] in _ALLOWED and length < 20:
                length += 1
            if length >= 20:
                return True
        start = found + 1
    return _has_discord(text)


def _is_bot_id(first_part: str) -> bool:
    """A real bot token's first part is the unpadded base64 of the bot's numeric id (17-20 digits)."""
    try:
        decoded = base64.b64decode(first_part + "=" * (-len(first_part) % 4), validate=True).decode("ascii")
    except ValueError:
        return False
    return decoded.isdigit() and 17 <= len(decoded) <= 20


def _selected_matches(text: str) -> list[tuple[int, int, str]]:
    """All non-overlapping matches, earliest first, then priority order at the same position."""
    if not _could_be_secret(text):
        return []
    selected: list[tuple[int, int, str]] = []
    for match in _MASTER.finditer(text):
        group = match.lastgroup or ""
        if group == "discord" and not _is_bot_id(match.group().split(".", 1)[0]):
            continue
        selected.append((match.start(group), match.end(), _LABELS[group]))
    return selected


def mask_secrets(text: str, *, shapes: list[str] | None = None) -> str:
    """Return ``text`` with each key-shaped match replaced by ``[key hidden]``.

    With ``SEVERIAN_MASK_SECRETS`` unset the input is returned unchanged, byte for byte.  When
    switched on, ``shapes`` (if given) receives each matched shape name once, in first-seen order.
    """
    if not secret_masking_enabled():
        return text
    if not text:
        return text
    matches = _selected_matches(text)
    if not matches:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end, shape in matches:
        parts.append(text[cursor:start])
        parts.append(PLACEHOLDER)
        cursor = end
        if shapes is not None and shape not in shapes:
            shapes.append(shape)
    parts.append(text[cursor:])
    return "".join(parts)


__all__ = [
    "PLACEHOLDER",
    "SECRET_MASK_SWITCH",
    "mask_secrets",
    "secret_masking_enabled",
]
