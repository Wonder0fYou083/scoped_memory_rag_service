from __future__ import annotations

from dataclasses import dataclass
import re


_EXPLICIT_REQUEST_RE = re.compile(
    r"(?:骂(?:死|惨|哭|爆)?(?:他|她|它|人|队友|对面)|"
    r"喷(?:死|惨|哭|爆)?(?:他|她|它|人|队友|对面)|"
    r"用(?:脏话|粗口)|带脏字|嘴臭|攻击性拉满|越脏越好|"
    r"狠狠地?(?:骂|喷)|往死里(?:骂|喷)|给我(?:骂|喷)|开喷)"
)

_PROFANITY = {
    "他妈",
    "妈的",
    "傻逼",
    "煮币",
    "sb",
    "操你",
    "草你",
    "脑残",
    "屎",
    "垃圾",
    "狗东西",
    "菜逼",
    "弱智",
    "蠢货",
    "唐逼",
    "妈了个逼",
    "司马了",
}

_ANGER_TERMS = {
    "气死",
    "火大",
    "血压",
    "崩溃",
    "炸了",
    "受不了",
    "忍不了",
    "破防",
    "恶心",
    "滚",
    "闭嘴",
    "去死",
    "蠢",
    "废物",
}


@dataclass(slots=True, frozen=True)
class AngerAssessment:
    score: float
    explicit_toxic_request: bool
    matched_signals: tuple[str, ...]

    def should_retrieve(self, *, threshold: float) -> bool:
        return self.explicit_toxic_request or self.score >= threshold


class RuleBasedAngerDetector:
    """Deterministic anger gate; it does not send user text to another model."""

    def assess(self, text: str) -> AngerAssessment:
        normalized = text.casefold().strip()
        explicit = bool(_EXPLICIT_REQUEST_RE.search(normalized))
        signals: list[str] = []
        profanity_hits = [term for term in _PROFANITY if term in normalized]
        anger_hits = [term for term in _ANGER_TERMS if term in normalized]
        signals.extend(sorted(profanity_hits))
        signals.extend(sorted(anger_hits))

        score = min(0.5, 0.2 * len(profanity_hits))
        score += min(0.35, 0.14 * len(anger_hits))
        exclamations = text.count("!") + text.count("！")
        question_bursts = text.count("?") + text.count("？")
        score += min(0.12, exclamations * 0.03)
        if question_bursts >= 3:
            score += 0.06
        if len(text) >= 12 and text.isupper():
            score += 0.08
        return AngerAssessment(
            score=max(0.0, min(1.0, score)),
            explicit_toxic_request=explicit,
            matched_signals=tuple(signals),
        )
