from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.core.errors import GroqAuthError, GroqNoKeyError, GroqRateLimitError
from app.providers import create_provider
from app.providers.base import CancellationToken
from app.providers.groq import GroqProvider, build_prompt
from app.services import secrets
from tests.conftest import requires_ffmpeg  # noqa: F401
from tests.test_openrouter_provider import noop, request_for, words_payload


@pytest.fixture
def groq_key(monkeypatch):
    accounts: list[str] = []

    def load(service=None, account=secrets.ACCOUNT):
        accounts.append(account)
        return "gsk-test" if account == secrets.GROQ_ACCOUNT else None

    monkeypatch.setattr("app.providers.groq.secrets.load_api_key", load)
    return accounts


def multipart_fields(request: httpx.Request) -> dict[str, list[str]]:
    """Text fields of a multipart body, by name (repeated names keep every value)."""
    boundary = request.headers["Content-Type"].split("boundary=")[1].encode()
    fields: dict[str, list[str]] = {}
    for part in request.content.split(b"--" + boundary):
        head, _, body = part.partition(b"\r\n\r\n")
        if b'name="' not in head or b"filename=" in head:
            continue
        name = head.split(b'name="')[1].split(b'"')[0].decode()
        fields.setdefault(name, []).append(body.rstrip(b"\r\n").decode())
    return fields


def groq_request(audio, **options):
    options.setdefault("model", "whisper-large-v3")
    return request_for(audio, **options)


def test_registered_as_groq():
    assert isinstance(create_provider("groq"), GroqProvider)


def test_missing_groq_key_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("app.providers.groq.secrets.load_api_key", lambda **_: None)
    provider = GroqProvider(base_url="http://mock")
    with pytest.raises(GroqNoKeyError):
        provider.transcribe_sync(
            groq_request(tmp_path / "missing.wav"), noop, CancellationToken()
        )


def test_prompt_stops_before_the_whisper_limit():
    terms = [f"term{index:03d}" for index in range(200)]
    prompt = build_prompt(terms)
    assert prompt.startswith("term000, term001")
    assert len(prompt) <= 600
    assert prompt.endswith(terms[len(prompt.split(", ")) - 1])


@requires_ffmpeg
def test_sends_multipart_with_word_timestamps_and_context(groq_key, sine_wav):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={**words_payload(0.0), "language": "English"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GroqProvider(base_url="http://mock", http_client=client)
    request = groq_request(sine_wav)
    request.context_terms = ["Politecnico", "eigenvalue"]
    result = provider.transcribe_sync(request, noop, CancellationToken())

    assert groq_key == [secrets.GROQ_ACCOUNT]
    (sent,) = seen
    assert sent.url.path == "/audio/transcriptions"
    assert sent.headers["Authorization"] == "Bearer gsk-test"
    fields = multipart_fields(sent)
    assert fields["model"] == ["whisper-large-v3"]
    assert fields["response_format"] == ["verbose_json"]
    assert fields["timestamp_granularities[]"] == ["word", "segment"]
    assert fields["language"] == ["en"]
    assert fields["prompt"] == ["Politecnico, eigenvalue"]
    assert b'name="file"; filename=' in sent.content

    assert result.language == "en"
    assert [word.text for segment in result.segments for word in segment.words] == [
        "Welcome",
        "lecture.",
    ]
    assert result.meta["groq_model"] == "whisper-large-v3"
    assert result.meta["context_applied"] == "prompt"
    assert "openrouter_model" not in result.meta


@requires_ffmpeg
def test_auth_failure_is_not_retried(groq_key, sine_wav):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GroqProvider(base_url="http://mock", http_client=client)
    with pytest.raises(GroqAuthError):
        provider.transcribe_sync(groq_request(sine_wav), noop, CancellationToken())
    assert calls["n"] == 1


@requires_ffmpeg
def test_rate_limit_is_retried(groq_key, sine_wav, monkeypatch):
    monkeypatch.setattr("app.providers.openrouter._RETRY_BACKOFF", (0.01,))
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={})
        return httpx.Response(200, json=words_payload(0.0))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GroqProvider(base_url="http://mock", http_client=client)
    result = provider.transcribe_sync(groq_request(sine_wav), noop, CancellationToken())

    assert calls["n"] == 2
    assert len(result.segments) == 2


@requires_ffmpeg
def test_persistent_rate_limit_explains_the_free_tier(groq_key, sine_wav, monkeypatch):
    monkeypatch.setattr("app.providers.openrouter._RETRY_BACKOFF", (0.01,))
    monkeypatch.setattr("app.providers.openrouter._CHUNK_RETRY_PAUSE", 0.01)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Rate limit reached"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GroqProvider(base_url="http://mock", http_client=client)
    with pytest.raises(GroqRateLimitError) as caught:
        provider.transcribe_sync(groq_request(sine_wav), noop, CancellationToken())
    assert "free tier" in caught.value.user_message


def test_key_files_are_separate_per_provider(monkeypatch, tmp_path):
    monkeypatch.setenv("PT_SIMULATE_PLATFORM", "win32")
    monkeypatch.setenv("PT_KEY_FILE", str(tmp_path / "openrouter.key"))

    secrets.store_api_key("sk-or-1")
    secrets.store_api_key("gsk-1", account=secrets.GROQ_ACCOUNT)

    assert secrets.load_api_key() == "sk-or-1"
    assert secrets.load_api_key(account=secrets.GROQ_ACCOUNT) == "gsk-1"
    assert (tmp_path / "groq.key").read_text() == "gsk-1"
    assert secrets.delete_api_key(account=secrets.GROQ_ACCOUNT) is True
    assert secrets.load_api_key() == "sk-or-1"


@requires_ffmpeg
def test_groq_job_runs_through_the_pipeline(groq_key, paths, sine_wav):
    import json

    from app.models.domain import AppSettings, Job, JobConfig, LanguageChoice, ProviderName
    from app.services.pipeline import PipelineContext, run_pipeline

    models: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        models.append(multipart_fields(request)["model"])
        return httpx.Response(200, json=words_payload(0.0))

    job = Job(
        source_path=str(sine_wav),
        source_filename=sine_wav.name,
        config=JobConfig(provider=ProviderName.GROQ, language=LanguageChoice.ENGLISH),
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = PipelineContext(
        job=job,
        settings=AppSettings(),
        paths=paths,
        output_dir=paths.default_output_dir,
        work_dir=paths.temp_dir / "jobs" / job.id,
        provider=GroqProvider(base_url="http://mock", http_client=client),
    )
    outcome = run_pipeline(ctx)

    assert job.config.groq_model == "whisper-large-v3"
    assert models == [["whisper-large-v3"]]
    payload = json.loads(Path(outcome.outputs["json"]).read_text())
    assert payload["provider_meta"]["groq_model"] == "whisper-large-v3"
    assert payload["model_key"] == "groq"
    assert "Welcome" in json.dumps(payload["segments"])
