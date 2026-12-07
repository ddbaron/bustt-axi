"""Tests for CLI validation, AXI TOON contract, local E2E flow, and LOC size script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import toon_format

from butts_cli import __version__
from butts_cli.cli import main, parse_args
from butts_cli.models import ChunkInfo, ChunkPlan

LOCAL_URL = "http://127.0.0.1:8080/v1"


def _run_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


_AMBIENT_ENV_VARS = (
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


@pytest.fixture(autouse=True)
def _isolated_user_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in _AMBIENT_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("flag", ["--version", "-v", "-V"])
def test_version_flags_print_bare_version(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run_cli([flag], capsys)
    assert code == 0
    assert out.strip() == __version__
    assert err == ""


def test_home_view_and_help_emit_valid_toon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    code, out, err = _run_cli([], capsys)
    assert code == 0
    assert err == ""
    doc = toon_format.decode(out)
    assert "bin" in doc
    assert "description" in doc
    assert "0 JSON transcripts found" in str(doc["transcripts"])

    # Create a transcript and verify home view shows live state
    tdir = tmp_path / "transcripts"
    tdir.mkdir()
    (tdir / "demo.json").write_text('{"segments": []}', encoding="utf-8")
    code2, out2, _ = _run_cli([], capsys)
    assert code2 == 0
    doc2 = toon_format.decode(out2)
    assert "1 of 1 total" in str(doc2["transcripts_count"])

    code_h, out_h, err_h = _run_cli(["--help"], capsys)
    assert code_h == 0
    assert err_h == ""
    help_doc = toon_format.decode(out_h)
    assert "usage" in help_doc
    assert "flags" in help_doc


def test_doctor_and_unknown_flag_errors(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run_cli(["doctor", "--backend", "local"], capsys)
    assert code == 0
    assert err == ""
    doc = toon_format.decode(out)
    assert doc["backend"] == "local"
    assert doc["base_url"] == LOCAL_URL
    assert doc["transcriptions_url"] == f"{LOCAL_URL}/audio/transcriptions"
    assert doc["diarize"] is False
    assert doc["rate_per_minute_usd"] == 0

    code_bad, out_bad, err_bad = _run_cli(["--unknown-flag"], capsys)
    assert code_bad == 2
    assert err_bad == ""
    err_doc = toon_format.decode(out_bad)
    assert "unrecognized arguments" in str(err_doc["error"])
    assert "--backend" in str(err_doc["help"])

    code_limits, out_limits, _ = _run_cli(["doctor", "--max-chunk-seconds", "0"], capsys)
    assert code_limits == 2
    limits_doc = toon_format.decode(out_limits)
    assert "max-chunk-seconds" in str(limits_doc["error"])


def test_fast_preset_clamps_to_backend_chunk_limit(capsys: pytest.CaptureFixture[str]) -> None:
    code_local, out_local, _ = _run_cli(
        ["doctor", "--backend", "local", "--large-file-strategy", "fast"], capsys
    )
    assert code_local == 0
    assert toon_format.decode(out_local)["max_chunk_seconds"] == 90

    code_openai, out_openai, _ = _run_cli(
        ["doctor", "--large-file-strategy", "fast"], capsys
    )
    assert code_openai == 0
    assert toon_format.decode(out_openai)["max_chunk_seconds"] == 600


def test_legacy_preset_respects_explicit_and_abbreviated_flags() -> None:
    preset = parse_args(["--large-file-strategy", "legacy", "memo.mp4"])
    assert preset.preprocess_audio == "never"
    assert preset.chunking == "auto"

    explicit = parse_args(
        [
            "--large-file-strategy",
            "legacy",
            "--preprocess",
            "always",
            "--chunk",
            "none",
            "memo.mp4",
        ]
    )
    assert explicit.preprocess_audio == "always"
    assert explicit.chunking == "none"

    defaults = parse_args(["memo.mp4"])
    assert defaults.preprocess_audio == "auto"
    assert defaults.chunking == "auto"


def test_base_url_credentials_never_reach_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run_cli(
        ["--base-url", "https://alice:hunter2@example.test/v1", "memo.webm"], capsys
    )
    assert code == 2
    assert err == ""
    assert "hunter2" not in out
    error_doc = toon_format.decode(out)
    assert "credentials" in str(error_doc["error"])


def test_offline_commands_ignore_invalid_backend_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_dir = tmp_path / ".config" / "butts"
    config_dir.mkdir(parents=True)
    (config_dir / "config.json").write_text(
        json.dumps({"max_chunk_seconds": "90s"}), encoding="utf-8"
    )
    transcript = tmp_path / "call.json"
    transcript.write_text(
        json.dumps(
            {
                "file": "call.webm",
                "language": "en",
                "duration_seconds": 5.0,
                "segments": [
                    {"speaker": "SPEAKER_0", "start": 0.0, "end": 5.0, "text": "Hello"}
                ],
                "pricing": {"rate_per_minute_usd": 0.0},
            }
        ),
        encoding="utf-8",
    )
    map_file = tmp_path / "map.json"
    map_file.write_text(json.dumps({"SPEAKER_0": "Derek"}), encoding="utf-8")
    out_dir = tmp_path / "out"

    code_remap, _, err_remap = _run_cli(
        [
            str(transcript),
            "--remap-only",
            "--speaker-map",
            str(map_file),
            "--out",
            str(out_dir),
            "--format",
            "json",
            "--overwrite",
        ],
        capsys,
    )
    assert code_remap == 0
    assert err_remap == ""
    remapped = json.loads((out_dir / "call.json").read_text(encoding="utf-8"))
    assert remapped["segments"][0]["speaker"] == "Derek"

    code_inspect, out_inspect, err_inspect = _run_cli(
        [str(transcript), "--inspect-speakers"], capsys
    )
    assert code_inspect == 0
    assert err_inspect == ""
    inspect_doc = toon_format.decode(out_inspect)
    assert inspect_doc["mode"] == "inspect-speakers"


@pytest.mark.parametrize(
    "argv",
    [
        ["--overwrite", "--skip-existing", "a.webm"],
        ["--apply-speaker-map", "a.webm"],
        ["--remap-only", "a.json"],
        ["--remap-only", "--inspect-speakers", "--speaker-map", "m.json", "a.json"],
        ["--max-chunk-mb", "0", "a.webm"],
        ["--max-chunk-seconds", "-5", "a.webm"],
    ],
)
def test_flag_validation_returns_usage_exit_code_2(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run_cli(argv, capsys)
    assert code == 2
    assert err == ""
    doc = toon_format.decode(out)
    assert "error" in doc and "help" in doc


@pytest.mark.parametrize("api_key_flag", ["--api-key", "--api-k"])
def test_secret_redacted_from_stdout_errors(
    api_key_flag: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sk-super-secret-test-key-12345"
    # Trigger a missing file error whose path contains the secret
    missing = tmp_path / f"{secret}.webm"
    code, out, err = _run_cli([api_key_flag, secret, str(missing)], capsys)
    assert code == 1
    assert err == ""
    assert secret not in out
    assert "[REDACTED]" in out


def test_config_abbreviation_secret_redacted_from_stdout_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sk-config-secret-test-key-67890"
    cfg_file = tmp_path / "butts.json"
    cfg_file.write_text(json.dumps({"api_key": secret}), encoding="utf-8")
    missing = tmp_path / f"{secret}.webm"
    code, out, err = _run_cli(["--conf", str(cfg_file), str(missing)], capsys)
    assert code == 1
    assert err == ""
    assert secret not in out
    assert "[REDACTED]" in out


def test_end_to_end_local_stt_cli_run_and_verbose_on_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ambient-openai-key")
    media = tmp_path / "memo.webm"
    media.write_bytes(b"fake-audio")
    out_dir = tmp_path / "out"

    plan = ChunkPlan(source=media, chunks=[ChunkInfo(path=media, start=0.0, end=6.0)])
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.ok = True
    mock_resp.json.return_value = {
        "language": "en",
        "duration": 6.0,
        "segments": [{"start": 0.0, "end": 6.0, "text": "Local transcription works."}],
    }

    with (
        patch("butts_cli.pipeline.prepare_chunks", return_value=plan),
        patch("butts_cli.backend.requests.post", return_value=mock_resp) as mock_post,
    ):
        code, out, err = _run_cli(
            [
                str(media),
                "--backend",
                "local",
                "--base-url",
                LOCAL_URL,
                "--out",
                str(out_dir),
                "--format",
                "json+txt",
                "--verbose",
            ],
            capsys,
        )

    assert code == 0
    assert mock_post.call_args.kwargs["headers"] == {}
    assert "[butts]" in err  # verbose logs stay on stderr
    summary = toon_format.decode(out)
    assert summary["status"] == "ok"
    assert summary["backend"] == "local"
    assert summary["model"] == "tdt-0.6b-v3-f16"
    assert summary["diarized"] is False
    assert summary["estimated_cost_usd"] == 0

    transcript = json.loads((out_dir / "memo.json").read_text(encoding="utf-8"))
    assert transcript["model"] == "tdt-0.6b-v3-f16"
    assert transcript["diarized"] is False
    assert transcript["pricing"]["rate_per_minute_usd"] == 0.0
    assert transcript["pricing"]["estimated_cost_usd"] == 0.0
    assert transcript["segments"][0]["speaker"] == "SPEAKER_0"
    assert transcript["segments"][0]["text"] == "Local transcription works."


def test_check_file_size_script_thresholds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "check_file_size.py"
    spec = importlib.util.spec_from_file_location("check_file_size", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    ok_file = tmp_path / "ok.py"
    ok_file.write_text("x = 1\n" * 500, encoding="utf-8")
    warn_file = tmp_path / "warn.py"
    warn_file.write_text("x = 1\n" * 501, encoding="utf-8")
    err_file = tmp_path / "err.py"
    err_file.write_text("x = 1\n" * 1000, encoding="utf-8")

    assert module.main([str(ok_file)]) == 0
    out_ok = capsys.readouterr()
    assert "OK" in out_ok.out
    assert out_ok.err == ""

    assert module.main([str(warn_file)]) == 0
    out_warn = capsys.readouterr()
    assert "WARNING:" in out_warn.err

    assert module.main([str(err_file)]) == 1
    out_err = capsys.readouterr()
    assert "ERROR:" in out_err.err
