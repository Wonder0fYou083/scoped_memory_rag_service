from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
import unicodedata

from scoped_memory.models import StoredGameKnowledge, StoredGameSlang


_TOKEN_RE = re.compile(r"[\w]+", flags=re.UNICODE)
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


@dataclass(slots=True, frozen=True)
class IndexKey:
    value: str
    source: str
    priority: int


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold().strip()
    return " ".join(_TOKEN_RE.findall(normalized))


def query_hash(value: str) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def query_keys(value: str) -> tuple[str, ...]:
    normalized = normalize_text(value)
    if not normalized:
        return ()
    keys: list[str] = [normalized]
    keys.extend(normalized.split())
    for sequence in _CJK_RE.findall(normalized):
        keys.append(sequence)
        for width in (2, 3, 4):
            if len(sequence) < width:
                continue
            keys.extend(
                sequence[index : index + width]
                for index in range(len(sequence) - width + 1)
            )
    return tuple(dict.fromkeys(key for key in keys if key))


def _field_keys(value: str, *, source: str, priority: int) -> list[IndexKey]:
    normalized = normalize_text(value)
    return [
        IndexKey(
            key,
            source if key == normalized else f"{source}_fragment",
            priority if key == normalized else max(0, priority - 30),
        )
        for key in query_keys(value)
    ]


def knowledge_index_keys(knowledge: StoredGameKnowledge) -> tuple[IndexKey, ...]:
    keys: list[IndexKey] = []
    keys.extend(_field_keys(knowledge.title, source="title", priority=100))
    for tag in knowledge.tags:
        keys.extend(_field_keys(tag, source="tag", priority=80))
    keys.extend(
        _field_keys(knowledge.subcategory, source="subcategory", priority=60)
    )
    keys.extend(_field_keys(knowledge.category, source="category", priority=40))
    return _deduplicate_index_keys(keys)


def slang_index_keys(slang: StoredGameSlang) -> tuple[IndexKey, ...]:
    keys: list[IndexKey] = []
    keys.extend(_field_keys(slang.term, source="term", priority=100))
    if slang.chinese_name:
        keys.extend(
            _field_keys(slang.chinese_name, source="chinese_name", priority=100)
        )
    if slang.map_name:
        keys.extend(_field_keys(slang.map_name, source="map_name", priority=85))
    for tag in slang.tags:
        keys.extend(_field_keys(tag, source="tag", priority=80))
    keys.extend(
        _field_keys(slang.category_label, source="category_label", priority=60)
    )
    keys.extend(_field_keys(slang.category, source="category", priority=40))
    return _deduplicate_index_keys(keys)


def _deduplicate_index_keys(keys: list[IndexKey]) -> tuple[IndexKey, ...]:
    by_value: dict[str, IndexKey] = {}
    for key in keys:
        existing = by_value.get(key.value)
        if existing is None or key.priority > existing.priority:
            by_value[key.value] = key
    return tuple(by_value.values())
