from typing import Literal

from pydantic import BaseModel, Field, model_validator


class JobOptions(BaseModel):
    target_duration_seconds: float = Field(default=60, gt=0, le=60)
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, gt=0)
    category: str | None = Field(default=None, max_length=80)
    mood: str | None = Field(default=None, max_length=32)
    language: str | None = Field(default=None, max_length=32, description="Explicit language code; Hindi/Nepali Devanagari lyrics require hi or ne.")
    lyrics: str | None = Field(default=None, max_length=20000, description="Original lyrics supplied by VerseServer; source of truth for CTC alignment and displayed wording.")
    romanized_lyrics: str | None = Field(default=None, max_length=30000, description="Optional Romanized display correction corresponding word-for-word to lyrics; legacy Romanized-only input is also accepted.")
    transcription_model: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    synchronization_offset_ms: float | None = Field(default=None, ge=-1000, le=1000)
    visual_instructions: str | None = Field(default=None, max_length=500)
    background_provider: Literal["procedural", "diffusers_local"] | None = None
    width: int = Field(default=720, ge=360, le=1080)
    height: int = Field(default=1280, ge=640, le=1920)
    fps: int = Field(default=30, ge=15, le=60)
    background: str = Field(default="dark_gradient", pattern="^(dark_gradient|solid)$")

    @model_validator(mode="after")
    def timestamps_pair(self):
        if (self.start_seconds is None) != (self.end_seconds is None):
            raise ValueError("start_seconds and end_seconds must be supplied together")
        if self.end_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        if abs((self.width / self.height) - (9 / 16)) > 0.02:
            raise ValueError("width and height must use a 9:16 vertical aspect ratio")
        if self.lyrics and any("\u0900" <= char <= "\u097f" for char in self.lyrics):
            language = (self.language or "").lower().replace("_", "-").split("-")[0]
            if language not in {"hi", "ne", "hindi", "nepali"}:
                raise ValueError("Devanagari lyrics require explicit language='hi' or language='ne'.")
        return self


class JobAccepted(BaseModel):
    job_id: str
    request_id: str
    status: str
    status_url: str
    idempotent_replay: bool = False


class JobStatus(BaseModel):
    job_id: str
    request_id: str
    status: Literal["QUEUED", "PROCESSING", "COMPLETED", "FAILED", "CANCELLED"]
    stage: str
    progress: int
    created_at: str
    updated_at: str
    error: dict | None = None
    result_url: str | None = None


class RevisionRequest(BaseModel):
    revision_idempotency_key: str = Field(min_length=1, max_length=128)
    reason: Literal["unsuitable_section", "incorrect_lyrics", "incorrect_synchronization", "incorrect_timestamp", "video_rendering", "category_language", "general"]
    feedback: str = Field(default="", max_length=4000)
    corrected_lyrics: str | None = Field(default=None, max_length=20000, description="Corrected original-script lyric text used as CTC source text.")
    corrected_romanized_lyrics: str | None = Field(default=None, max_length=20000, description="Romanized display correction; retains one-to-one word correspondence with corrected_lyrics.")
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, gt=0)
    category: str | None = Field(default=None, max_length=80)
    mood: str | None = Field(default=None, max_length=32)
    language: str | None = Field(default=None, max_length=32)
    synchronization_offset_ms: float | None = Field(default=None, ge=-1000, le=1000)
    visual_instructions: str | None = Field(default=None, max_length=500)
    background_provider: Literal["procedural", "diffusers_local"] | None = None

    @model_validator(mode="after")
    def validate_revision(self):
        if (self.start_seconds is None) != (self.end_seconds is None):
            raise ValueError("revision timestamps must be supplied together")
        if self.end_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        if self.reason == "incorrect_lyrics" and not (self.corrected_lyrics or self.corrected_romanized_lyrics or self.feedback.strip()):
            raise ValueError("lyric revisions require corrected_lyrics or feedback")
        if self.reason == "incorrect_timestamp" and self.start_seconds is None:
            raise ValueError("incorrect_timestamp revisions require a new start_seconds and end_seconds")
        if self.reason == "category_language" and not (self.category or self.mood or self.language or self.feedback.strip()):
            raise ValueError("category_language revisions require category, language, or feedback")
        return self
