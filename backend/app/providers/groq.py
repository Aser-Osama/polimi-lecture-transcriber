"""Groq speech-to-text provider (Whisper on GroqCloud).

Groq exposes an OpenAI-compatible endpoint:
POST {base}/audio/transcriptions as multipart/form-data with the audio file,
`model`, `response_format=verbose_json` and `timestamp_granularities[]` set
to `word` and `segment`. The response carries `text`, `segments` and `words`
in the same shape OpenRouter returns, so chunking, parallelism, retries and
merging are inherited from OpenRouterProvider; only the request differs.

Groq's free tier limits requests and audio seconds per hour and per day. A
429 carries Retry-After, which the shared retry logic honors.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from app.core.errors import (
    GroqAuthError,
    GroqError,
    GroqNoKeyError,
    GroqRateLimitError,
)
from app.providers.openrouter import (
    _MAX_ATTEMPTS,
    _RETRY_BACKOFF,
    _RETRY_STATUSES,
    OpenRouterProvider,
    _retry_delay,
)
from app.services import secrets
from app.services.chunking import Chunk
from app.services.groq_models import get_groq_model

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
# Whisper's prompt is capped at 224 tokens; stay well below it.
_PROMPT_MAX_CHARS = 600


def build_prompt(terms: list[str]) -> str:
    """Comma-separated context terms that fit Whisper's prompt limit."""
    prompt = ""
    for term in terms:
        candidate = f"{prompt}, {term}" if prompt else term
        if len(candidate) > _PROMPT_MAX_CHARS:
            break
        prompt = candidate
    return prompt


class GroqProvider(OpenRouterProvider):
    name = "groq"
    label = "Groq"
    meta_model_field = "groq_model"
    fatal_errors = (GroqAuthError,)

    def _default_base_url(self) -> str:
        return os.environ.get("PT_GROQ_BASE_URL", DEFAULT_BASE_URL).rstrip("/")

    def _model_spec(self, model_id: str):
        return get_groq_model(model_id)

    def _api_key(self) -> str:
        api_key = secrets.load_api_key(account=secrets.GROQ_ACCOUNT)
        if not api_key:
            raise GroqNoKeyError("No Groq API key stored")
        return api_key

    def _post_chunk(
        self,
        client,
        model_id: str,
        chunk: Chunk,
        language: str | None,
        api_key: str,
        verbose: bool,
        context_terms: list[str] | None = None,
        context_mode: str = "none",
    ) -> tuple[dict, bool]:
        """POST one chunk. Groq always supports verbose_json, so verbose stays on."""
        data: dict[str, Any] = {
            "model": model_id,
            "response_format": "verbose_json",
            "timestamp_granularities[]": ["word", "segment"],
            "temperature": "0",
        }
        if language:
            data["language"] = language
        if context_terms and context_mode == "prompt":
            prompt = build_prompt(context_terms)
            if prompt:
                data["prompt"] = prompt
        audio = chunk.path.read_bytes()
        headers = {"Authorization": f"Bearer {api_key}"}

        last_error: Exception | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = client.post(
                    f"{self._base_url}/audio/transcriptions",
                    data=data,
                    files={"file": (chunk.path.name, audio, "audio/mpeg")},
                    headers=headers,
                )
            except Exception as exc:  # httpx transport errors
                last_error = exc
                if attempt < _MAX_ATTEMPTS - 1:
                    time.sleep(_RETRY_BACKOFF[min(attempt, len(_RETRY_BACKOFF) - 1)])
                    continue
                raise GroqError(
                    f"Groq request failed: {exc}",
                    user_message="Could not reach Groq. Check your internet connection.",
                ) from exc

            status = response.status_code
            if status in (401, 403):
                raise GroqAuthError(f"Groq auth failed ({status}): {response.text[:200]}")
            if status in _RETRY_STATUSES and attempt < _MAX_ATTEMPTS - 1:
                time.sleep(_retry_delay(response, attempt))
                continue
            if status == 429:
                raise GroqRateLimitError(f"Groq rate limited: {response.text[:300]}")
            if status != 200:
                raise GroqError(
                    f"Groq error {status}: {response.text[:300]}",
                    user_message=f"Groq request failed (HTTP {status}).",
                )
            try:
                payload = response.json()
            except ValueError as exc:
                raise GroqError(
                    f"Groq returned invalid JSON: {exc}",
                    user_message="Groq returned an unexpected response.",
                ) from exc
            if language:
                # Groq reports the language by name ("English"); keep the code.
                payload["language"] = language
            return payload, True
        raise GroqError(
            f"Groq request failed after retries: {last_error}",
            user_message="Groq request failed after several attempts.",
        )
