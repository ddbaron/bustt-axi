"""Tests for backend config resolution and OpenAI-compatible HTTP client."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from butts_cli.backend import OpenAICompatibleBackend, parse_segments
from butts_cli.config import resolve_backend_config
from butts_cli.models import (
    DEFAULT_TRANSCRIPTION_MODEL,
    LOCAL_DEFAULT_BASE_URL,
    LOCAL_DEFAULT_MODEL,
    UNLABELLED_SPEAKER,
    ChunkInfo,
    CliError,
)


def _mock_response(
    status_code: int = 200, payload: dict | None = None, text: str = ""
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.text = text or (json.dumps(payload) if payload is not None else "")
    resp.json.return_value = payload
    return resp


def test_config_defaults_to_openai_and_supports_local_preset() -> None:
    openai_cfg = resolve_backend_config(environ={})
    assert openai_cfg.name == "openai"
    assert openai_cfg.model == DEFAULT_TRANSCRIPTION_MODEL
    assert openai_cfg.diarize is True
    assert openai_cfg.require_api_key is True
    assert openai_cfg.max_chunk_mb == 24
    assert openai_cfg.max_chunk_seconds == 1200.0
    assert openai_cfg.rate_per_minute_usd == 0.006

    local_cfg = resolve_backend_config(backend="local", environ={})
    assert local_cfg.name == "local"
    assert local_cfg.base_url == LOCAL_DEFAULT_BASE_URL
    assert local_cfg.transcriptions_url == f"{LOCAL_DEFAULT_BASE_URL}/audio/transcriptions"
    assert local_cfg.model == LOCAL_DEFAULT_MODEL
    assert local_cfg.diarize is False
    assert local_cfg.require_api_key is False
    assert local_cfg.max_chunk_mb == 15
    assert local_cfg.max_chunk_seconds == 90.0
    assert local_cfg.rate_per_minute_usd == 0.0


def test_config_precedence_flags_over_env_over_file(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "backend": "local",
                "base_url": "http://100.67.26.91:8080/v1",
                "model": "from-file",
                "diarize": False,
                "max_chunk_seconds": 80,
            }
        ),
        encoding="utf-8",
    )

    from_file = resolve_backend_config(config_path=cfg_file, environ={})
    assert from_file.model == "from-file"
    assert from_file.max_chunk_seconds == 80.0

    from_env = resolve_backend_config(
        config_path=cfg_file,
        environ={"BUTTS_MODEL": "from-env", "BUTTS_DIARIZE": "true"},
    )
    assert from_env.model == "from-env"
    assert from_env.diarize is True

    from_flags = resolve_backend_config(
        config_path=cfg_file,
        environ={"BUTTS_MODEL": "from-env"},
        model="from-flag",
        diarize=False,
    )
    assert from_flags.model == "from-flag"
    assert from_flags.diarize is False


def test_local_stt_backend_sends_verbose_json_without_auth_and_labels_speaker_0(
    tmp_path: Path,
) -> None:
    chunk_file = tmp_path / "clip.webm"
    chunk_file.write_bytes(b"fake-opus")
    chunk = ChunkInfo(path=chunk_file, start=0.0, end=4.0)

    cfg = resolve_backend_config(backend="local", environ={})
    backend = OpenAICompatibleBackend(cfg)

    parakeet_payload = {
        "task": "transcribe",
        "language": "en",
        "duration": 3.955,
        "text": "Hello world, this is a test.",
        "segments": [{"id": 0, "start": 0.0, "end": 3.955, "text": "Hello world, this is a test."}],
        "words": [{"word": "Hello", "start": 0.0, "end": 0.48, "conf": 1.0}],
    }

    with patch(
        "butts_cli.backend.requests.post", return_value=_mock_response(200, parakeet_payload)
    ) as mock_post:
        result = backend.transcribe(chunk)

    _, kwargs = mock_post.call_args
    assert kwargs["headers"] == {}
    assert kwargs["data"] == {"model": LOCAL_DEFAULT_MODEL, "response_format": "verbose_json"}
    assert "chunking_strategy" not in kwargs["data"]

    assert result.language == "en"
    assert len(result.segments) == 1
    assert result.segments[0].speaker == UNLABELLED_SPEAKER
    assert result.segments[0].text == "Hello world, this is a test."


def test_future_local_diarized_endpoint_plugs_in_without_cli_changes(tmp_path: Path) -> None:
    chunk_file = tmp_path / "meeting.webm"
    chunk_file.write_bytes(b"fake-opus")
    chunk = ChunkInfo(path=chunk_file, start=0.0, end=10.0)

    cfg = resolve_backend_config(
        base_url="http://100.67.26.91:8080/v1",
        model="parakeet-diarize-v1",
        diarize=True,
        environ={},
    )
    assert cfg.require_api_key is False
    assert cfg.rate_per_minute_usd == 0.0
    assert cfg.response_format == "diarized_json"

    diarized_payload = {
        "language": "en",
        "segments": [
            {"speaker": "SPEAKER_0", "start": 0.0, "end": 3.0, "text": "Hi"},
            {"speaker": "SPEAKER_1", "start": 3.0, "end": 6.0, "text": "Hello"},
        ],
    }

    backend = OpenAICompatibleBackend(cfg)
    with patch(
        "butts_cli.backend.requests.post", return_value=_mock_response(200, diarized_payload)
    ) as mock_post:
        result = backend.transcribe(chunk)

    _, kwargs = mock_post.call_args
    assert kwargs["headers"] == {}
    assert kwargs["data"]["response_format"] == "diarized_json"
    assert kwargs["data"]["chunking_strategy"] == "auto"
    assert [s.speaker for s in result.segments] == ["SPEAKER_0", "SPEAKER_1"]


def test_diarized_400_error_suggests_no_diarize_and_retries_503(tmp_path: Path) -> None:
    chunk_file = tmp_path / "clip.webm"
    chunk_file.write_bytes(b"fake")
    chunk = ChunkInfo(path=chunk_file, start=0.0, end=5.0)

    cfg = resolve_backend_config(
        base_url="http://100.67.26.91:8080/v1",
        model=LOCAL_DEFAULT_MODEL,
        diarize=True,
        environ={},
    )
    backend = OpenAICompatibleBackend(cfg, max_attempts=2)

    bad_resp = _mock_response(
        400, text='{"error":{"message":"unsupported response_format \'diarized_json\'"}}'
    )
    with patch("butts_cli.backend.requests.post", return_value=bad_resp):
        with pytest.raises(CliError) as exc_info:
            backend.transcribe(chunk)
    assert "--no-diarize" in exc_info.value.help_line

    # Transient 503 retries and succeeds
    ok_resp = _mock_response(
        200,
        {"language": "en", "segments": [{"speaker": "A", "start": 0.0, "end": 1.0, "text": "Ok"}]},
    )
    with (
        patch("butts_cli.backend.requests.post", side_effect=[_mock_response(503), ok_resp]),
        patch("butts_cli.backend.time.sleep"),
    ):
        recovered = backend.transcribe(chunk)
    assert len(recovered.segments) == 1


def test_parse_segments_text_fallback_when_unlabelled() -> None:
    segs = parse_segments(
        {"text": "Fallback only.", "duration": 2.5},
        default_speaker=UNLABELLED_SPEAKER,
    )
    assert len(segs) == 1
    assert segs[0].speaker == UNLABELLED_SPEAKER
    assert segs[0].end == 2.5
    assert segs[0].text == "Fallback only."
