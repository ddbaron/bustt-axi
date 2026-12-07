"""Tests for the OpenAI-compatible transcription backend and response parsing."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from butts_cli.backend import OpenAICompatibleBackend, parse_segments
from butts_cli.config import resolve_backend_config
from butts_cli.models import (
    LOCAL_DEFAULT_MODEL,
    UNLABELLED_SPEAKER,
    BackendConfig,
    ChunkInfo,
    CliError,
    ExitCode,
)

LOCAL_URL = "http://127.0.0.1:8080/v1"


def _mock_response(
    status_code: int = 200, payload: dict | None = None, text: str = ""
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.text = text or (json.dumps(payload) if payload is not None else "")
    resp.json.return_value = payload
    return resp


def _send_mocked(
    cfg: BackendConfig,
    chunk: ChunkInfo,
    payload: dict,
) -> MagicMock:
    backend = OpenAICompatibleBackend(cfg)
    with patch(
        "butts_cli.backend.requests.post", return_value=_mock_response(200, payload)
    ) as mock_post:
        backend.transcribe(chunk)
    return mock_post


def test_local_stt_backend_sends_verbose_json_without_auth_and_labels_speaker_0(
    tmp_path: Path,
) -> None:
    chunk_file = tmp_path / "clip.webm"
    chunk_file.write_bytes(b"fake-opus")
    chunk = ChunkInfo(path=chunk_file, start=0.0, end=4.0)

    cfg = resolve_backend_config(
        backend="local",
        base_url=LOCAL_URL,
        environ={"OPENAI_API_KEY": "sk-ambient-openai-key"},
        home=tmp_path,
    )
    assert cfg.api_key == ""
    assert cfg.require_api_key is False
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
        base_url=LOCAL_URL,
        model="parakeet-diarize-v1",
        diarize=True,
        environ={},
        home=tmp_path,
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
        base_url=LOCAL_URL,
        model=LOCAL_DEFAULT_MODEL,
        diarize=True,
        environ={},
        home=tmp_path,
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


def test_openai_config_key_not_sent_to_overridden_non_openai_endpoint(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"backend": "openai", "api_key": "cfg-openai-key"}), encoding="utf-8"
    )
    cfg = resolve_backend_config(
        base_url=LOCAL_URL, config_path=cfg_file, environ={}, home=tmp_path
    )
    assert cfg.api_key == ""

    chunk_file = tmp_path / "clip.webm"
    chunk_file.write_bytes(b"fake-opus")
    mock_post = _send_mocked(
        cfg,
        ChunkInfo(path=chunk_file, start=0.0, end=1.0),
        {
            "language": "en",
            "segments": [{"speaker": "SPEAKER_0", "start": 0.0, "end": 1.0, "text": "Hi"}],
        },
    )
    assert mock_post.call_args.kwargs["headers"] == {}


def test_local_config_key_not_sent_to_openai_endpoint(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"backend": "local", "api_key": "local-secret"}), encoding="utf-8"
    )
    cfg = resolve_backend_config(
        base_url="https://api.openai.com/v1", config_path=cfg_file, environ={}, home=tmp_path
    )
    assert cfg.api_key == ""
    assert cfg.require_api_key is True

    chunk_file = tmp_path / "clip.webm"
    chunk_file.write_bytes(b"fake-opus")
    mock_post = _send_mocked(
        cfg,
        ChunkInfo(path=chunk_file, start=0.0, end=1.0),
        {"language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": "Hi"}]},
    )
    assert mock_post.call_args.kwargs["headers"] == {}


def test_parse_segments_normalizes_null_text() -> None:
    segments = parse_segments(
        {"segments": [{"speaker": "SPEAKER_0", "start": 0.0, "end": 1.0, "text": None}]}
    )
    assert [segment.text for segment in segments] == [""]

    empty_list = parse_segments(
        {"text": None, "duration": 5.0, "segments": []},
        default_speaker=UNLABELLED_SPEAKER,
    )
    assert empty_list == []
    assert parse_segments({"text": None}, default_speaker=UNLABELLED_SPEAKER) == []


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "Hello", "duration": "n/a"},
        {"text": "Hello", "duration": "n/a", "segments": []},
        {"text": "Hello", "duration": -1.0},
    ],
)
def test_parse_segments_rejects_invalid_duration(payload: dict) -> None:
    with pytest.raises(CliError) as exc_info:
        parse_segments(payload, default_speaker=UNLABELLED_SPEAKER)
    error = exc_info.value
    assert error.exit_code == ExitCode.FAILURE
    assert "duration" in error.message


@pytest.mark.parametrize(
    ("timing", "field"),
    [
        ({"start": -1.0, "end": 1.0}, "start"),
        ({"start": 0.0, "end": -1.0}, "end"),
        ({"start": 2.0, "end": 1.0}, "end"),
        ({"start": float("inf"), "end": 1.0}, "start"),
        ({"start": 0.0, "end": float("nan")}, "end"),
        ({"start": 0.0, "end": 1.0, "chunk_index": -1}, "chunk_index"),
        ({"start": 0.0, "end": 1.0, "chunk_index": 1.5}, "chunk_index"),
    ],
)
def test_parse_segments_rejects_invalid_timings(timing: dict, field: str) -> None:
    payload = {"segments": [{"speaker": "SPEAKER_0", "text": "Hi", **timing}]}
    with pytest.raises(CliError) as exc_info:
        parse_segments(payload)
    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert field in exc_info.value.message


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"error": "model not loaded"},
        {"text": 123},
        {"segments": [], "text": {"error": "bad"}},
        {
            "segments": [
                {"speaker": "SPEAKER_0", "start": 0.0, "end": 1.0, "text": 123}
            ]
        },
    ],
)
def test_parse_segments_rejects_missing_or_non_string_text(payload: dict) -> None:
    with pytest.raises(CliError) as exc_info:
        parse_segments(payload, default_speaker=UNLABELLED_SPEAKER)
    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert "text" in exc_info.value.message


def test_parse_segments_text_fallback_when_unlabelled() -> None:
    segs = parse_segments(
        {"text": "Fallback only.", "duration": 2.5},
        default_speaker=UNLABELLED_SPEAKER,
    )
    assert len(segs) == 1
    assert segs[0].speaker == UNLABELLED_SPEAKER
    assert segs[0].end == 2.5
    assert segs[0].text == "Fallback only."
