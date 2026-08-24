from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Protocol

from scoped_memory.retrieval.keying import normalize_text


CORE_MEMORY_SLOTS = (
    "communication_style",
    "preferred_role",
    "play_style",
    "coordination_style",
    "game_coordination",
    "preferred_language",
)


@dataclass(slots=True, frozen=True)
class RouteDecision:
    slots: tuple[str, ...] = ()
    knowledge_keys: tuple[str, ...] = ()
    slang_keys: tuple[str, ...] = ()
    scope_intent: str = "any"
    source: str = "none"
    confidence: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.confidence <= 1:
            raise ValueError("router confidence must be within [0, 1]")
        if self.scope_intent not in {"any", "user", "teammate"}:
            raise ValueError("unsupported scope_intent")


class QueryRouter(Protocol):
    @property
    def model_name(self) -> str: ...

    async def route(self, text: str) -> RouteDecision: ...


_SLOT_TERMS = {
    "communication_style": (
        "communication style", "response style", "reply style", "沟通方式", "回复方式",
        "怎么跟我说", "简短回复", "详细回复",
    ),
    "preferred_role": (
        "preferred role", "which role", "what role", "角色", "位置", "玩什么",
        "适合我的角色", "应该选谁",
    ),
    "play_style": (
        "play style", "how do i play", "打法", "游戏风格", "激进", "保守",
    ),
    "coordination_style": (
        "coordination style", "across games", "长期配合", "配合习惯", "怎么配合",
    ),
    "game_coordination": (
        "game coordination", "this game", "this match", "这局", "本局", "这场",
    ),
    "preferred_language": (
        "preferred language", "which language", "speak chinese", "语言", "中文交流",
        "英文交流",
    ),
}


class RuleBasedQueryRouter:
    @property
    def model_name(self) -> str:
        return "rules-v1"

    async def route(self, text: str) -> RouteDecision:
        normalized = normalize_text(text)
        slots = tuple(
            slot
            for slot, terms in _SLOT_TERMS.items()
            if any(normalize_text(term) in normalized for term in terms)
        )
        teammate_terms = ("teammate", "队友", "搭档", "一起", "配合")
        scope_intent = (
            "teammate"
            if any(term in normalized for term in teammate_terms)
            else "user"
        )
        return RouteDecision(
            slots=slots[:3],
            scope_intent=scope_intent,
            source="rule" if slots else "none",
            confidence=1.0 if slots else 0.0,
        )


class OnnxQueryRouter:
    """Constrained ONNX classifier loaded from a pinned local model directory.

    The manifest contains ``labels`` entries with ``kind`` (slot, knowledge,
    slang, or scope) and ``value``. No identifier can be emitted by this model.
    """

    def __init__(
        self,
        model_directory: str | Path,
        *,
        confidence_threshold: float = 0.85,
        max_labels: int = 3,
    ) -> None:
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be within [0, 1]")
        if max_labels <= 0:
            raise ValueError("max_labels must be positive")
        root = Path(model_directory)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        model_path = root / manifest.get("model_file", "model.onnx")
        expected_hash = str(manifest.get("sha256", "")).casefold()
        if len(expected_hash) != 64:
            raise ValueError("router manifest must contain the model SHA-256")
        actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("router model checksum does not match its manifest")
        labels = tuple(manifest["labels"])
        activation = str(manifest.get("activation", "sigmoid")).casefold()
        if activation not in {"sigmoid", "softmax"}:
            raise ValueError("router manifest contains an invalid activation")
        allowed_kinds = {"slot", "knowledge", "slang", "scope"}
        for label in labels:
            if label.get("kind") not in allowed_kinds or not str(
                label.get("value", "")
            ).strip():
                raise ValueError("router manifest contains an invalid label")
            if label["kind"] == "scope" and label["value"] not in {
                "any", "user", "teammate"
            }:
                raise ValueError("router manifest contains an invalid scope label")
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as error:  # pragma: no cover - optional production path
            raise RuntimeError(
                "ONNX routing requires onnxruntime, tokenizers, and numpy"
            ) from error
        self._np = np
        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self._tokenizer = Tokenizer.from_file(
            str(root / manifest.get("tokenizer_file", "tokenizer.json"))
        )
        self._labels = labels
        self._activation = activation
        self._model_name = str(manifest.get("model_name", "onnx-router"))
        self._threshold = confidence_threshold
        self._max_labels = max_labels

    @property
    def model_name(self) -> str:
        return self._model_name

    async def route(self, text: str) -> RouteDecision:
        return await asyncio.to_thread(self._route_sync, text)

    def _route_sync(self, text: str) -> RouteDecision:
        encoded = self._tokenizer.encode(text)
        input_ids = self._np.asarray([encoded.ids], dtype="int64")
        attention_mask = self._np.ones_like(input_ids)
        inputs = {item.name for item in self._session.get_inputs()}
        feed = {"input_ids": input_ids}
        if "attention_mask" in inputs:
            feed["attention_mask"] = attention_mask
        logits = self._session.run(None, feed)[0][0]
        values = tuple(float(value) for value in logits)
        probabilities = (
            _softmax(values)
            if self._activation == "softmax"
            else tuple(_sigmoid(value) for value in values)
        )
        selected = sorted(
            (
                (score, label)
                for score, label in zip(probabilities, self._labels, strict=True)
                if score >= self._threshold
            ),
            key=lambda item: item[0],
            reverse=True,
        )[: self._max_labels]
        slots = tuple(item[1]["value"] for item in selected if item[1]["kind"] == "slot")
        knowledge = tuple(
            item[1]["value"] for item in selected if item[1]["kind"] == "knowledge"
        )
        slang = tuple(item[1]["value"] for item in selected if item[1]["kind"] == "slang")
        scope = next(
            (item[1]["value"] for item in selected if item[1]["kind"] == "scope"),
            "any",
        )
        confidence = selected[0][0] if selected else 0.0
        return RouteDecision(
            slots=slots,
            knowledge_keys=knowledge,
            slang_keys=slang,
            scope_intent=scope,
            source="onnx" if selected else "none",
            confidence=confidence,
        )


def _softmax(values: tuple[float, ...]) -> tuple[float, ...]:
    if not values:
        return ()
    maximum = max(values)
    exponentials = tuple(math.exp(value - maximum) for value in values)
    total = sum(exponentials)
    return tuple(value / total for value in exponentials)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)
