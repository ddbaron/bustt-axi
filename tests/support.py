"""Shared helpers for the in-process CLI test modules."""

from __future__ import annotations

from pathlib import Path

import pytest

from butts_cli.cli import main

LOCAL_URL = "http://127.0.0.1:8080/v1"

AMBIENT_ENV_VARS = (
    "BUTTS_CONFIG",
    "BUTTS_BACKEND",
    "BUTTS_BASE_URL",
    "BUTTS_MODEL",
    "BUTTS_API_KEY",
    "BUTTS_DIARIZE",
    "BUTTS_MAX_CHUNK_MB",
    "BUTTS_MAX_CHUNK_SECONDS",
    "OPENAI_API_KEY",
    "OPENAI_API_BASE",
    "OPENAI_AUDIO_TRANSCRIPTIONS_URL",
)


def run_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    """Invoke the CLI in-process and return (exit code, stdout, stderr)."""

    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def isolate_user_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point HOME at a temp dir and drop ambient backend configuration."""

    monkeypatch.setenv("HOME", str(tmp_path))
    for name in AMBIENT_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
