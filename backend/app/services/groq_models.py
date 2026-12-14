"""Groq speech-to-text model catalog.

Groq serves Whisper through an OpenAI-compatible endpoint:
POST https://api.groq.com/openai/v1/audio/transcriptions (multipart upload).
`verbose_json` with `timestamp_granularities[]=word,segment` returns word and
segment timestamps. The `prompt` field (up to 224 tokens) carries context
terms, which Whisper uses to bias spelling.
"""

from __future__ import annotations

from app.services.openrouter_models import OpenRouterModelSpec

GROQ_MODELS: tuple[OpenRouterModelSpec, ...] = (
    OpenRouterModelSpec(
        model_id="whisper-large-v3",
        display_name="Whisper Large V3 (recommended)",
        description="Most accurate Whisper on Groq, word timestamps, context via prompt.",
        timestamps="words",
        context="prompt",
    ),
    OpenRouterModelSpec(
        model_id="whisper-large-v3-turbo",
        display_name="Whisper Large V3 Turbo",
        description="Faster, cheaper Whisper variant on Groq, slightly less accurate.",
        timestamps="words",
        context="prompt",
    ),
)

DEFAULT_GROQ_MODEL = "whisper-large-v3"

_BY_ID = {spec.model_id: spec for spec in GROQ_MODELS}


def is_known_groq_model(model_id: str) -> bool:
    return model_id in _BY_ID


def get_groq_model(model_id: str) -> OpenRouterModelSpec:
    try:
        return _BY_ID[model_id]
    except KeyError:
        raise KeyError(f"Unknown Groq model: {model_id}") from None


def groq_model_choices() -> list[dict]:
    return [
        {
            "id": spec.model_id,
            "display_name": spec.display_name,
            "description": spec.description,
            "timestamps": spec.timestamps,
            "context_support": spec.context,
            "default": spec.model_id == DEFAULT_GROQ_MODEL,
        }
        for spec in GROQ_MODELS
    ]
