"""Tests for backend configuration resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from butts_cli.cli import parse_args
from butts_cli.config import effective_secrets, resolve_backend_config
from butts_cli.models import (
    DEFAULT_TRANSCRIPTION_MODEL,
    LOCAL_DEFAULT_MODEL,
    CliError,
    ExitCode,
)

LOCAL_URL = "http://127.0.0.1:8080/v1"


def test_config_defaults_to_openai_and_supports_local_preset(tmp_path: Path) -> None:
    openai_cfg = resolve_backend_config(environ={}, home=tmp_path)
    assert openai_cfg.name == "openai"
    assert openai_cfg.model == DEFAULT_TRANSCRIPTION_MODEL
    assert openai_cfg.diarize is True
    assert openai_cfg.require_api_key is True
    assert openai_cfg.max_chunk_mb == 24
    assert openai_cfg.max_chunk_seconds == 1200.0
    assert openai_cfg.rate_per_minute_usd == 0.006

    local_cfg = resolve_backend_config(backend="local", environ={}, home=tmp_path)
    assert local_cfg.name == "local"
    assert local_cfg.base_url == LOCAL_URL
    assert local_cfg.transcriptions_url == f"{LOCAL_URL}/audio/transcriptions"
    assert local_cfg.model == LOCAL_DEFAULT_MODEL
    assert local_cfg.diarize is False
    assert local_cfg.require_api_key is False
    assert local_cfg.max_chunk_mb == 15
    assert local_cfg.max_chunk_seconds == 90.0
    assert local_cfg.rate_per_minute_usd == 0.0


def test_default_config_prefers_renamed_path_and_falls_back_to_legacy(tmp_path: Path) -> None:
    legacy = tmp_path / ".config" / "butts" / "config.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text('{"model": "legacy-model"}', encoding="utf-8")
    assert resolve_backend_config(environ={}, home=tmp_path).model == "legacy-model"

    renamed = tmp_path / ".config" / "bustt-axi" / "config.json"
    renamed.parent.mkdir()
    renamed.write_text('{"model": "renamed-model"}', encoding="utf-8")
    assert resolve_backend_config(environ={}, home=tmp_path).model == "renamed-model"
    assert resolve_backend_config(environ={"BUTTS_CONFIG": str(legacy)}).model == "legacy-model"


def test_config_precedence_flags_over_env_over_file(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "backend": "local",
                "base_url": LOCAL_URL,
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


def test_config_numeric_settings_are_usage_errors_naming_the_source(tmp_path: Path) -> None:
    cases = [
        ({"max_chunk_seconds": "90s"}, "max_chunk_seconds"),
        ({"max_chunk_mb": "many"}, "max_chunk_mb"),
        ({"max_chunk_mb": 0}, "max_chunk_mb"),
        ({"max_chunk_seconds": -5}, "max_chunk_seconds"),
        ({"rate_per_minute_usd": -0.006}, "rate_per_minute_usd"),
    ]
    cfg_file = tmp_path / "config.json"
    for payload, field in cases:
        cfg_file.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(CliError) as exc_info:
            resolve_backend_config(config_path=cfg_file, environ={})
        error = exc_info.value
        assert error.exit_code == ExitCode.USAGE
        assert field in error.message
        assert str(cfg_file) in f"{error.message} {error.help_line}"


@pytest.mark.parametrize(
    "env",
    [
        {"BUTTS_MAX_CHUNK_MB": "zero"},
        {"BUTTS_MAX_CHUNK_MB": "0"},
        {"BUTTS_MAX_CHUNK_SECONDS": "90s"},
        {"BUTTS_MAX_CHUNK_SECONDS": "-1"},
    ],
)
def test_env_chunk_limits_are_validated_during_resolution(
    tmp_path: Path, env: dict[str, str]
) -> None:
    with pytest.raises(CliError) as exc_info:
        resolve_backend_config(environ=env, home=tmp_path)
    assert exc_info.value.exit_code == ExitCode.USAGE
    assert next(iter(env)) in exc_info.value.message


def test_fast_large_file_preset_wins_over_env_but_not_explicit_flag(tmp_path: Path) -> None:
    environ = {"BUTTS_MAX_CHUNK_SECONDS": "1200"}
    preset = parse_args(["--large-file-strategy", "fast", "meeting.webm"])
    preset_cfg = resolve_backend_config(
        max_chunk_seconds=preset.max_chunk_seconds,
        large_file_strategy=preset.large_file_strategy,
        environ=environ,
        home=tmp_path,
    )
    assert preset_cfg.max_chunk_seconds == 600.0

    explicit = parse_args(
        ["--large-file-strategy", "fast", "--max-chunk-seconds", "1200", "meeting.webm"]
    )
    explicit_cfg = resolve_backend_config(
        max_chunk_seconds=explicit.max_chunk_seconds,
        large_file_strategy=explicit.large_file_strategy,
        environ=environ,
        home=tmp_path,
    )
    assert explicit_cfg.max_chunk_seconds == 1200.0

    abbreviated = parse_args(
        ["--large-file-strategy", "fast", "--max-chunk-sec", "1200", "meeting.webm"]
    )
    abbreviated_cfg = resolve_backend_config(
        max_chunk_seconds=abbreviated.max_chunk_seconds,
        large_file_strategy=abbreviated.large_file_strategy,
        environ=environ,
        home=tmp_path,
    )
    assert abbreviated_cfg.max_chunk_seconds == 1200.0

    local_preset = parse_args(
        ["--backend", "local", "--large-file-strategy", "fast", "meeting.webm"]
    )
    local_preset_cfg = resolve_backend_config(
        backend=local_preset.backend,
        max_chunk_seconds=local_preset.max_chunk_seconds,
        large_file_strategy=local_preset.large_file_strategy,
        environ=environ,
        home=tmp_path,
    )
    assert local_preset_cfg.max_chunk_seconds == 90.0

    local_explicit = parse_args(
        [
            "--backend",
            "local",
            "--large-file-strategy",
            "fast",
            "--max-chunk-seconds",
            "300",
            "meeting.webm",
        ]
    )
    local_explicit_cfg = resolve_backend_config(
        backend=local_explicit.backend,
        max_chunk_seconds=local_explicit.max_chunk_seconds,
        large_file_strategy=local_explicit.large_file_strategy,
        environ=environ,
        home=tmp_path,
    )
    assert local_explicit_cfg.max_chunk_seconds == 300.0


def test_base_url_credentials_are_rejected_without_echoing_them(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"base_url": "https://alice:hunter2@example.test/v1"}), encoding="utf-8"
    )
    for kwargs in (
        {"base_url": "https://alice:hunter2@example.test/v1"},
        {"config_path": cfg_file},
    ):
        with pytest.raises(CliError) as exc_info:
            resolve_backend_config(environ={}, home=tmp_path, **kwargs)
        error = exc_info.value
        rendered = f"{error.message} {error.help_line}"
        assert error.exit_code == ExitCode.USAGE
        assert "credentials" in rendered
        assert "hunter2" not in rendered


def test_explicit_key_is_sent_to_non_openai_endpoint(tmp_path: Path) -> None:
    ambient = {"OPENAI_API_KEY": "sk-ambient-openai-key"}

    flag_cfg = resolve_backend_config(
        backend="local", base_url=LOCAL_URL, api_key="flag-key", environ=ambient, home=tmp_path
    )
    assert flag_cfg.api_key == "flag-key"

    env_cfg = resolve_backend_config(
        backend="local",
        base_url=LOCAL_URL,
        environ={**ambient, "BUTTS_API_KEY": "env-key"},
        home=tmp_path,
    )
    assert env_cfg.api_key == "env-key"


def test_config_api_key_used_only_for_configured_non_openai_endpoint(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"backend": "local", "base_url": LOCAL_URL, "api_key": "cfg-local-key"}),
        encoding="utf-8",
    )
    configured = resolve_backend_config(config_path=cfg_file, environ={})
    assert configured.api_key == "cfg-local-key"

    cfg_file.write_text(json.dumps({"api_key": "cfg-openai-key"}), encoding="utf-8")
    overridden = resolve_backend_config(
        backend="local", base_url=LOCAL_URL, config_path=cfg_file, environ={}
    )
    assert overridden.api_key == ""
    generic_openai = resolve_backend_config(config_path=cfg_file, environ={})
    assert generic_openai.api_key == "cfg-openai-key"

    cfg_file.write_text(
        json.dumps({"base_url": "http://other.local:8080/v1", "api_key": "cfg-other-key"}),
        encoding="utf-8",
    )
    cross_overridden = resolve_backend_config(
        base_url="https://api.openai.com/v1", config_path=cfg_file, environ={}
    )
    assert cross_overridden.api_key == ""

    cfg_file.write_text(
        json.dumps({"backend": "openai", "api_key": "cfg-openai-backend-key"}),
        encoding="utf-8",
    )
    configured_openai = resolve_backend_config(config_path=cfg_file, environ={})
    assert configured_openai.api_key == "cfg-openai-backend-key"


@pytest.mark.parametrize(
    ("kwargs", "environ"),
    [
        ({"base_url": LOCAL_URL}, {}),
        ({}, {"BUTTS_BASE_URL": LOCAL_URL}),
        ({}, {"OPENAI_API_BASE": LOCAL_URL}),
        ({}, {"OPENAI_AUDIO_TRANSCRIPTIONS_URL": f"{LOCAL_URL}/audio/transcriptions"}),
    ],
)
def test_openai_config_key_not_forwarded_to_overridden_non_openai_endpoint(
    tmp_path: Path, kwargs: dict, environ: dict
) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"backend": "openai", "api_key": "cfg-openai-key"}), encoding="utf-8"
    )
    cfg = resolve_backend_config(config_path=cfg_file, environ=environ, home=tmp_path, **kwargs)
    assert cfg.base_url == LOCAL_URL
    assert cfg.api_key == ""


def test_non_openai_config_key_not_forwarded_to_openai_endpoint(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"backend": "local", "api_key": "local-secret"}), encoding="utf-8"
    )
    cfg = resolve_backend_config(
        base_url="https://api.openai.com/v1", config_path=cfg_file, environ={}, home=tmp_path
    )
    assert cfg.api_key == ""
    assert cfg.require_api_key is True

    ambient = resolve_backend_config(
        base_url="https://api.openai.com/v1",
        config_path=cfg_file,
        environ={"OPENAI_API_KEY": "sk-ambient-openai-key"},
        home=tmp_path,
    )
    assert ambient.api_key == "sk-ambient-openai-key"


@pytest.mark.parametrize(
    "payload",
    [
        {"backend": None},
        {"base_url": None},
        {"model": None},
        {"api_key": None},
    ],
)
def test_config_null_string_values_behave_like_unset(tmp_path: Path, payload: dict) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(payload), encoding="utf-8")

    cfg = resolve_backend_config(config_path=cfg_file, environ={}, home=tmp_path)
    assert cfg.name == "openai"
    assert cfg.base_url == "https://api.openai.com/v1"
    assert cfg.model == DEFAULT_TRANSCRIPTION_MODEL
    assert cfg.api_key == ""
    assert effective_secrets(config_path=cfg_file, environ={}) == ()
