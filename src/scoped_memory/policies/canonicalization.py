from __future__ import annotations

import re
import unicodedata
from dataclasses import replace

from scoped_memory.models import MemoryCandidate


_SEPARATOR_RE = re.compile(r"[^\w]+", flags=re.UNICODE)
_UNDERSCORE_RE = re.compile(r"_+")


DEFAULT_VALUE_ALIASES = {
    "ar": "assault_rifle",
    "assault_rifles": "assault_rifle",
    "assault-rifle": "assault_rifle",
    "sniping": "sniper",
    "sniper_rifle": "sniper",
    "aggressively": "aggressive",
    "aggression": "aggressive",
    "defensively": "defensive",
}


def canonical_token(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    normalized = _SEPARATOR_RE.sub("_", normalized)
    return _UNDERSCORE_RE.sub("_", normalized).strip("_")


class RuleBasedCanonicalizer:
    """Deterministic, configurable canonicalization for memory identities/values."""

    def __init__(self, aliases: dict[str, str] | None = None) -> None:
        configured = DEFAULT_VALUE_ALIASES | (aliases or {})
        self._aliases = {
            canonical_token(key): canonical_token(value)
            for key, value in configured.items()
        }

    def canonicalize(self, candidate: MemoryCandidate) -> MemoryCandidate:
        slot = canonical_token(candidate.slot)
        value = canonical_token(candidate.value)
        value = self._aliases.get(value, value)
        if not slot or not value:
            raise ValueError("canonical slot and value cannot be empty")
        return replace(candidate, slot=slot, value=value)
