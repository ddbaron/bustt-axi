"""Workspace hook configuration preservation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from butts_cli.cli import main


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
