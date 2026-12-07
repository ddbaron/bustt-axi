"""Workspace hook configuration preservation."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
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
        assert "Remove or rename" in str(doc["help"])
        assert plugin.read_text(encoding="utf-8") == original

    code, doc = _run(argv, capsys)
    assert code == 1
    assert "unmanaged" in str(doc["error"])
    assert "Remove or rename" in str(doc["help"])
    assert plugin.read_text(encoding="utf-8") == original

    code, doc = _run([*argv, "--uninstall"], capsys)
    assert code == 0
    assert "unmanaged" in str(doc["status"])
    assert "nothing to remove" in str(doc["help"])
    assert plugin.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("argv0", ["src/butts_cli/cli.py", "bustt-axi"])
def test_hook_command_falls_back_to_a_runnable_module(
    argv0: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(tmp_path / argv0)])
    code, _ = _run(["setup", "hooks", "--agent", "claude"], capsys)
    assert code == 0

    settings = json.loads((tmp_path / ".claude/settings.json").read_text(encoding="utf-8"))
    command = settings["hooks"]["SessionStart"][0]["hooks"][0]["command"]
    assert command.startswith(f"{shlex.quote(sys.executable)} -m butts_cli.cli")

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("BUTTS_", "OPENAI_"))
    }
    env["HOME"] = str(tmp_path)
    result = subprocess.run(
        command, shell=True, cwd=tmp_path, capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr


def test_hooks_help_follows_reported_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    argv = ["setup", "hooks", "--agent", "claude"]
    install = "bustt-axi setup hooks --agent claude"

    code, doc = _run([*argv, "--status"], capsys)
    assert (code, doc["status"], doc["help"][0]) == (0, "not installed", install)

    code, doc = _run([*argv, "--dry-run"], capsys)
    assert (code, doc["status"], doc["help"][0]) == (0, "would install", install)

    code, doc = _run(argv, capsys)
    assert (code, doc["status"], doc["help"][0]) == (
        0,
        "installed",
        f"{install} --uninstall",
    )

    path = tmp_path / ".claude/settings.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    settings["hooks"]["SessionStart"][0]["hooks"][0]["command"] = (
        "old-bustt # bustt-axi workspace home"
    )
    path.write_text(json.dumps(settings), encoding="utf-8")

    code, doc = _run([*argv, "--status"], capsys)
    assert (code, doc["status"], doc["help"][0]) == (0, "repair needed", install)

    code, doc = _run(argv, capsys)
    assert (code, doc["status"], doc["help"][0]) == (
        0,
        "repaired",
        f"{install} --uninstall",
    )

    code, doc = _run([*argv, "--uninstall"], capsys)
    assert (code, doc["status"], doc["help"][0]) == (0, "removed", install)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize(
    ("agent", "relative_dir"),
    [("claude", ".claude"), ("codex", ".codex"), ("opencode", ".opencode/plugins")],
)
def test_hook_write_failures_report_the_workspace_path(
    agent: str,
    relative_dir: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    argv = ["setup", "hooks", "--agent", agent]
    assert main(argv) == 0
    capsys.readouterr()

    directory = tmp_path / relative_dir
    directory.chmod(0o555)
    try:
        code = main([*argv, "--uninstall"])
        doc = toon_format.decode(capsys.readouterr().out)
    finally:
        directory.chmod(0o755)

    assert code == 1
    assert f"Cannot manage {agent} integration" in str(doc["error"])


@pytest.mark.parametrize(
    "original",
    [
        "{not json",
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [
                        {"matcher": "startup", "hooks": "oops"},
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "bustt-axi # bustt-axi workspace home",
                                }
                            ]
                        },
                    ]
                }
            }
        ),
    ],
)
def test_unreadable_settings_report_blocked_and_refuse_removal(
    original: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".claude/settings.json"
    path.parent.mkdir()
    path.write_text(original, encoding="utf-8")
    argv = ["setup", "hooks", "--agent", "claude"]

    for operation in ("--status", "--dry-run"):
        code, doc = _run([*argv, operation], capsys)
        assert code == 0
        assert "blocked" in str(doc["status"])
        assert "could not be read" in str(doc["status"])
        assert "Fix the JSON" in str(doc["help"])

    for operation in ([], ["--uninstall"]):
        code, doc = _run([*argv, *operation], capsys)
        assert code == 1
        assert "could not be read" in str(doc["error"])
        assert "nothing to remove" not in str(doc["help"])
        assert "move it aside" not in str(doc["help"])
        assert path.read_text(encoding="utf-8") == original


def test_hook_repair_preserves_sessionstart_matcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".claude/settings.json"
    path.parent.mkdir()
    seeded = {
        "hooks": {
            "SessionStart": [
                {
                    "matcher": "startup",
                    "hooks": [
                        {"type": "command", "command": "old-bustt # bustt-axi workspace home"}
                    ],
                }
            ]
        }
    }
    path.write_text(json.dumps(seeded), encoding="utf-8")
    argv = ["setup", "hooks", "--agent", "claude"]

    code, doc = _run(argv, capsys)
    assert (code, doc["status"]) == (0, "repaired")
    settings = json.loads(path.read_text(encoding="utf-8"))
    group = settings["hooks"]["SessionStart"][0]
    assert group["matcher"] == "startup"
    assert group["hooks"][0]["command"].endswith("# bustt-axi workspace home")
    assert "old-bustt" not in group["hooks"][0]["command"]

    code, doc = _run(argv, capsys)
    assert (code, doc["status"]) == (0, "already installed")
    settings = json.loads(path.read_text(encoding="utf-8"))
    assert settings["hooks"]["SessionStart"][0]["matcher"] == "startup"
