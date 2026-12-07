"""Transcription, remap, inspection, and workspace hook CLI flows."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import toon_format
from support import LOCAL_URL, isolate_user_environment, run_cli

from butts_cli.models import ChunkInfo, ChunkPlan


@pytest.fixture(autouse=True)
def _isolated_user_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolate_user_environment(tmp_path, monkeypatch)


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
        code, out, err = run_cli(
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
    assert "[bustt-axi]" in err  # verbose logs stay on stderr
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


def test_txt_only_transcription_summary_includes_next_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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
        "segments": [{"start": 0.0, "end": 6.0, "text": "Hello."}],
    }

    with (
        patch("butts_cli.pipeline.prepare_chunks", return_value=plan),
        patch("butts_cli.backend.requests.post", return_value=mock_resp),
    ):
        code, out, _ = run_cli(
            [
                str(media),
                "--backend",
                "local",
                "--base-url",
                LOCAL_URL,
                "--out",
                str(out_dir),
                "--format",
                "txt",
            ],
            capsys,
        )

    doc = toon_format.decode(out)
    assert code == 0
    assert (out_dir / "memo.txt").exists()
    assert doc["written_count"] == 1
    assert doc["help"]


def test_txt_only_remap_summary_includes_next_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    transcript = tmp_path / "call.json"
    transcript.write_text(
        json.dumps({"segments": [{"speaker": "A", "start": 0.0, "end": 1.0, "text": "Hello"}]}),
        encoding="utf-8",
    )
    speaker_map = tmp_path / "map.json"
    speaker_map.write_text(json.dumps({"A": "Alice"}), encoding="utf-8")

    code, out, _ = run_cli(
        [
            str(transcript),
            "--remap-only",
            "--speaker-map",
            str(speaker_map),
            "--out",
            str(tmp_path / "out"),
            "--format",
            "txt",
        ],
        capsys,
    )

    doc = toon_format.decode(out)
    assert code == 0
    assert doc["written_count"] == 1
    assert doc["help"]


def test_speaker_preview_and_full_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "long recording.json"
    empty = tmp_path / "empty.json"
    text = "sample\n" * 100
    source.write_text(
        json.dumps({"segments": [{"speaker": "A", "start": 0, "end": 1, "text": text}]}),
        encoding="utf-8",
    )
    empty.write_text('{"segments":[]}', encoding="utf-8")
    argv = ["--inspect-speakers"]
    code, out, _ = run_cli([*argv, str(source), str(empty)], capsys)
    assert code == 0
    doc = toon_format.decode(out)
    assert (doc["file_count"], doc["segment_count"], doc["chunk_count"]) == (2, 1, 1)
    assert doc["files"][1]["chunks"] == "0 speaker segments found"
    preview = doc["files"][0]["chunks"][0]["speakers"][0]
    assert preview["original_chars"] == len(text)
    assert preview["examples"].endswith("…")
    assert any(f"--full -- '{source}'" in line for line in doc["help"])

    code, out, _ = run_cli([*argv, "--full", str(source)], capsys)
    assert code == 0
    doc = toon_format.decode(out)
    assert doc["files"][0]["chunks"][0]["speakers"][0]["examples"] == text
    assert all("--full" not in line for line in doc["help"])


def test_transcribe_skip_is_a_no_op_and_fields_are_opt_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "saved.wav"
    source.touch()
    output = tmp_path / "saved.json"
    output.write_text("existing", encoding="utf-8")
    argv = [str(source), "--out", str(tmp_path), "--skip-existing"]
    with patch("butts_cli.pipeline.prepare_chunks") as prepare:
        code, out, _ = run_cli(argv, capsys)
        assert code == 0
        doc = toon_format.decode(out)
        assert (doc["written_count"], doc["skipped_count"], doc["api_requests"]) == (0, 1, 0)
        assert set(doc["files"][0]) == {"input", "written", "skipped", "segments"}
        code, out, _ = run_cli([*argv, "--fields", "chunks,speakers"], capsys)
        assert code == 0
        assert toon_format.decode(out)["files"][0]["chunks"] is None
        code, _, _ = run_cli([*argv, "--fields", "unknown"], capsys)
        assert code == 2
    prepare.assert_not_called()
    assert output.read_text(encoding="utf-8") == "existing"


@pytest.mark.parametrize(
    ("agent", "relative_path"),
    [
        ("claude", ".claude/settings.json"),
        ("codex", ".codex/hooks.json"),
        ("opencode", ".opencode/plugins/bustt-axi.js"),
    ],
)
def test_hooks_install_repair_and_remove(
    agent: str,
    relative_path: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / relative_path
    argv = ["setup", "hooks", "--agent", agent]

    def executable(name: str) -> Path:
        script = tmp_path / name / "bustt-axi"
        script.parent.mkdir()
        script.write_text("#!/bin/sh\n", encoding="utf-8")
        script.chmod(0o755)
        return script

    monkeypatch.setattr(sys, "argv", [str(executable("old space"))])

    def run(*flags: str) -> str:
        code, out, err = run_cli([*argv, *flags], capsys)
        assert code == 0 and not err, out
        return toon_format.decode(out)["status"]

    assert run("--dry-run") == "would install"
    assert not path.exists()
    assert run() == "installed"
    original = path.read_bytes()
    assert b"old space" in original
    assert run() == "already installed"
    assert path.read_bytes() == original
    monkeypatch.setattr(sys, "argv", [str(executable("new space"))])
    assert run("--status") == "repair needed"
    assert run() == "repaired"
    assert b"new space" in path.read_bytes()
    assert run("--uninstall") == "removed"
    assert run("--status") == "not installed"


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_output_permission_error_names_the_path_and_permissions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "memo.wav"
    source.write_bytes(b"audio")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        code, out, _ = run_cli(
            [str(source), "--out", str(locked / "out"), "--skip-existing"], capsys
        )
    finally:
        locked.chmod(0o755)

    doc = toon_format.decode(out)
    assert code == 1
    assert str(locked / "out") in str(doc["error"])
    assert "Permission denied" in str(doc["error"])
    assert "permissions" in str(doc["help"][0])
    assert "Unexpected error" not in str(doc["error"])


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_transcript_read_error_names_the_path_and_permissions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    transcript = tmp_path / "call.json"
    transcript.write_text('{"segments": []}', encoding="utf-8")
    speaker_map = tmp_path / "map.json"
    speaker_map.write_text('{"A": "Alice"}', encoding="utf-8")
    transcript.chmod(0o000)
    try:
        code, out, _ = run_cli(
            [
                str(transcript),
                "--remap-only",
                "--speaker-map",
                str(speaker_map),
                "--out",
                str(tmp_path / "out"),
            ],
            capsys,
        )
    finally:
        transcript.chmod(0o644)

    doc = toon_format.decode(out)
    assert code == 1
    assert str(transcript) in str(doc["error"])
    assert "Permission denied" in str(doc["error"])
    assert "permissions" in str(doc["help"][0])
    assert "Unexpected error" not in str(doc["error"])


def test_unexpected_errors_keep_the_exception_detail(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch("butts_cli.axi.home_document", side_effect=RuntimeError("boom")):
        code, out, _ = run_cli([], capsys)

    doc = toon_format.decode(out)
    assert code == 1
    assert "boom" in str(doc["error"])
