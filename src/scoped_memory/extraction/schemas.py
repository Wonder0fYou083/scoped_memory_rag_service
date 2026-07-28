from pydantic import BaseModel, ConfigDict, Field, field_validator

from scoped_memory.models import MemoryScope


class ExtractedMemoryPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    scope: MemoryScope

    slot: str = Field(
        min_length=1,
        description="Stable memory category, such as preferred_role",
    )

    value: str = Field(
        min_length=1,
        description="Short canonical value",
    )

    content: str = Field(
        min_length=1,
        description="Self-contained human-readable memory",
    )

    confidence: float = Field(ge=0, le=1)
    importance: float = Field(ge=0, le=1)

    source_event_ids: list[str] = Field(min_length=1)

    @field_validator("source_event_ids")
    @classmethod
    def validate_source_event_ids(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("source_event_ids cannot contain empty values")
        if len(value) != len(set(value)):
            raise ValueError("source_event_ids must be unique")
        return value


class ExtractionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memories: list[ExtractedMemoryPayload]
