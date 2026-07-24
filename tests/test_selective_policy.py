import pytest

from scoped_memory.models import MemoryCandidate, MemoryScope
from scoped_memory.policies.selective import SelectiveMemoryPolicy


def make_candidate(**overrides) -> MemoryCandidate:
    fields = {
        "user_id": 105,
        "scope": MemoryScope.USER_GLOBAL,
        "slot": "preferred_role",
        "value": "sniper",
        "content": "User prefers playing sniper.",
        "confidence": 0.9,
        "importance": 0.8,
        "source_event_ids": ("event-1",),
    }
    fields.update(overrides)
    return MemoryCandidate(**fields)


def test_select_keeps_high_quality_candidate():
    policy = SelectiveMemoryPolicy()

    candidate = make_candidate(
        confidence=0.9,
        importance=0.8,
    )

    assert policy.select([candidate]) == [candidate]


def test_select_rejects_low_confidence():
    policy = SelectiveMemoryPolicy()

    candidate = make_candidate(
        confidence=0.69,
        importance=0.8,
    )

    assert policy.select([candidate]) == []


def test_select_rejects_low_importance():
    policy = SelectiveMemoryPolicy()

    candidate = make_candidate(
        confidence=0.9,
        importance=0.49,
    )

    assert policy.select([candidate]) == []


def test_select_accepts_threshold_boundaries():
    policy = SelectiveMemoryPolicy(
        min_confidence=0.7,
        min_importance=0.5,
    )

    candidate = make_candidate(
        confidence=0.7,
        importance=0.5,
    )

    assert policy.select([candidate]) == [candidate]


def test_select_handles_multiple_candidates():
    policy = SelectiveMemoryPolicy()

    accepted = make_candidate(
        slot="preferred_role",
        confidence=0.9,
        importance=0.8,
    )

    low_confidence = make_candidate(
        slot="temporary_mood",
        confidence=0.4,
        importance=0.8,
    )

    low_importance = make_candidate(
        slot="temporary_location",
        confidence=0.9,
        importance=0.2,
    )

    assert policy.select(
        [accepted, low_confidence, low_importance]
    ) == [accepted]


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_invalid_confidence_threshold_is_rejected(
    threshold: float,
):
    with pytest.raises(
        ValueError,
        match="min_confidence must be within",
    ):
        SelectiveMemoryPolicy(min_confidence=threshold)


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_invalid_importance_threshold_is_rejected(
    threshold: float,
):
    with pytest.raises(
        ValueError,
        match="min_importance must be within",
    ):
        SelectiveMemoryPolicy(min_importance=threshold)