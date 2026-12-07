"""Workspace hook configuration preservation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import toon_format

from butts_cli.cli import main


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict]:
    code = main(argv)
    return code, toon_format.decode(capsys.readouterr().out)


def test_hook_setup_preserves_other_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".claude/settings.json"
    path.parent.mkdir()
    existing = {
        "env": {"EXAMPLE": "value"},
        "hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "existing"}]}]},
    }
    path.write_text(json.dumps(existing), encoding="utf-8")
    argv = ["setup", "hooks", "--agent", "claude"]
    assert main(argv) == 0
    assert main([*argv, "--uninstall"]) == 0
    assert json.loads(path.read_text(encoding="utf-8")) == existing


def test_opencode_status_reports_unmanaged_plugin_without_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    plugin = tmp_path / ".opencode/plugins/bustt-axi.js"
    plugin.parent.mkdir(parents=True)
    original = "export const Mine = async () => ({})\n"
    plugin.write_text(original, encoding="utf-8")
    argv = ["setup", "hooks", "--agent", "opencode"]

    for operation in ("--status", "--dry-run"):
        code, doc = _run([*argv, operation], capsys)
        assert code == 0
        assert "unmanaged" in str(doc["status"])
        assert plugin.read_text(encoding="utf-8") == original

    for operation in ([], ["--uninstall"]):
        code, doc = _run([*argv, *operation], capsys)
        assert code == 1
        assert "unmanaged" in str(doc["error"])
        assert "--dry-run" not in str(doc["help"])
        assert plugin.read_text(encoding="utf-8") == original


def test_unreadable_settings_block_writes_but_not_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".claude/settings.json"
    path.parent.mkdir()
    original = "{not json"
    path.write_text(original, encoding="utf-8")
    argv = ["setup", "hooks", "--agent", "claude"]

    code, doc = _run([*argv, "--status"], capsys)
    assert code == 0
    assert "not installed" in str(doc["status"])

    code, doc = _run(argv, capsys)
    assert code == 1
    assert "--dry-run" not in str(doc["help"])
    assert path.read_text(encoding="utf-8") == original
