"""Exercise the public capture and context commands with representative hook payloads."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing
from io import BytesIO
from pathlib import Path

import pytest
import toon_format
from support import isolate_user_environment

from butts_cli.cli import main


@pytest.fixture(autouse=True)
def _isolated_user_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolate_user_environment(tmp_path, monkeypatch)


@pytest.mark.parametrize("argv", [[], ["context"]])
@pytest.mark.parametrize("history", ["missing", "present", "corrupt", "directory"])
def test_session_history_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    history: str,
) -> None:
    from butts_cli.sessionlog import capture_session

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    database = tmp_path / "state/bustt-axi/sessions.sqlite3"
    if history == "present":
        capture_session(
            BytesIO(b'{"session_id":"test","commands":["bustt-axi input.webm"]}'), tmp_path
        )
    elif history == "corrupt":
        database.parent.mkdir(parents=True)
        database.write_text("private log contents", encoding="utf-8")
    elif history == "directory":
        database.mkdir(parents=True)

    assert main(argv) == 0
    stdout, stderr = capsys.readouterr()
    assert stderr == ""
    doc = toon_format.decode(stdout)
    if history == "missing":
        assert doc["recent_sessions"] == 0
        assert "recent_sessions_warning" not in doc
        assert not database.parent.exists()
    elif history == "present":
        assert len(doc["recent_sessions"]) == 1
        assert doc["recent_sessions"][0]["transcribe"] == 1
        assert "recent_sessions_warning" not in doc
    else:
        assert doc["recent_sessions_warning"] == "Session history could not be read."
        assert "recent_sessions" not in doc
        assert "private log contents" not in stdout
        assert str(database) not in stdout


def _capture(command: str, payload: dict, cwd: Path) -> None:
    result = subprocess.run(
        command, shell=True, input=json.dumps(payload), cwd=cwd, capture_output=True, text=True
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")


def _claude_call(command: str) -> dict:
    return {
        "type": "assistant",
        "message": {
            "content": [{"type": "tool_use", "name": "Bash", "input": {"command": command}}]
        },
    }


def _codex_exec(expression: str) -> dict:
    return {
        "type": "response_item",
        "payload": {"type": "custom_tool_call", "name": "exec", "input": expression},
    }


def _codex_function(name: str, arguments: dict) -> dict:
    return {
        "type": "response_item",
        "payload": {
            "type": "function_call",
            "name": name,
            "arguments": json.dumps(arguments),
        },
    }


def _codex_call(command: str) -> dict:
    escaped = command.replace("\\", "\\\\").replace('"', '\\"')
    return _codex_exec(f'text(await tools.exec_command({{cmd:"{escaped}"}}))\n')


_SESSION_FIELDS = {"transcribe", "inspect-speakers", "remap-only"}


def _counts(capsys: pytest.CaptureFixture[str]) -> dict[str, int]:
    sessions = toon_format.decode(capsys.readouterr().out)["recent_sessions"]
    if not sessions:
        return {}
    assert len(sessions) == 1
    return {key: value for key, value in sessions[0].items() if key in _SESSION_FIELDS and value}


_CODEX_ROW_CASES = [
    (
        _codex_exec(
            'const r=await tools.exec_command({cmd:"OPENAI_API_KEY=sk-x bustt-axi in.webm"});'
        ),
        {"transcribe": 1},
    ),
    (
        _codex_exec("text(await tools.exec_command({cmd:`bustt-axi in.json --inspect-speakers`}))"),
        {"inspect-speakers": 1},
    ),
    (
        _codex_exec("await tools.exec_command({cmd:`bustt-axi ${input} --remap-only`})"),
        {},
    ),
    (
        _codex_function("shell", {"command": ["bash", "-lc", "uv run --locked bustt-axi in.webm"]}),
        {"transcribe": 1},
    ),
    (
        _codex_function(
            "shell", {"command": "env OPENAI_API_KEY=sk-x bustt-axi in.json --remap-only"}
        ),
        {"remap-only": 1},
    ),
    (
        _codex_function(
            "exec_command",
            {"command": "uv run --python 3.11 bustt-axi in.json --inspect-speakers"},
        ),
        {"inspect-speakers": 1},
    ),
    (
        _codex_exec('await tools.exec_command({"cmd":"uv run bustt-axi in.webm"})'),
        {"transcribe": 1},
    ),
    (
        _codex_exec("await tools.exec_command({'cmd' : 'bustt-axi in.json --inspect-speakers'})"),
        {"inspect-speakers": 1},
    ),
    (
        _codex_exec(
            'await tools.exec_command({yield_time_ms: 1000, cmd:"bustt-axi in.json --remap-only"})'
        ),
        {"remap-only": 1},
    ),
    (
        _codex_exec(
            'await tools.exec_command({cmd:"bustt-axi real.webm", '
            'meta: {cmd:"bustt-axi fake.webm"}})'
        ),
        {"transcribe": 1},
    ),
    (
        _codex_exec(
            'const calls=[tools.exec_command({cmd:"bustt-axi a.webm"}), '
            'tools.exec_command({cmd:"bustt-axi b.json --remap-only"})]'
        ),
        {"transcribe": 1, "remap-only": 1},
    ),
    (
        _codex_exec('const payload = {cmd:"bustt-axi fake.webm"}; console.log(payload)'),
        {},
    ),
    (
        _codex_exec('console.log(JSON.stringify({cmd:"bustt-axi fake.webm"}))'),
        {},
    ),
    (
        _codex_exec('await tools.apply_patch({cmd:"bustt-axi fake.webm"})'),
        {},
    ),
    (
        _codex_exec(
            "text(await tools.exec_command({cmd:`cat > notes.md <<'EOF'\n"
            'cmd:"OPENAI_API_KEY=sk-x bustt-axi in.webm"\n'
            'cmd:"bustt-axi in.json --inspect-speakers"\n'
            "EOF\n`}))\n"
        ),
        {},
    ),
    (
        _codex_exec("const s = 'await tools.exec_command({cmd:\"bustt-axi fake.webm\"})'"),
        {},
    ),
    (_codex_exec('// tools.exec_command({cmd:"bustt-axi fake.webm"})'), {}),
    (
        _codex_exec(
            'tools.exec_command({cmd:"bustt-axi real.json --inspect-speakers", '
            '/* cmd:"bustt-axi fake.json --remap-only" */})'
        ),
        {"inspect-speakers": 1},
    ),
]

_WRAPPED_COMMAND_CASES = [
    ("OPENAI_API_KEY=sk-x uv run bustt-axi in.webm", {"transcribe": 1}),
    ("OPENAI_API_KEY='sk x' bustt-axi in.webm --inspect-speakers", {"inspect-speakers": 1}),
    ("env OPENAI_API_KEY=sk-x bustt-axi in.json --remap-only", {"remap-only": 1}),
    ("env -u OPENAI_API_KEY uv run --python 3.11 bustt-axi in.webm", {"transcribe": 1}),
    ("OPENAI_API_KEY=sk-your-key \\\nuv run bustt-axi in.webm", {"transcribe": 1}),
    ("echo 'bustt-axi in.webm'", {}),
    (
        "cat > notes.md <<'EOF'\nIt's fine.\nEOF\n"
        "uv run bustt-axi interview.webm --out transcripts",
        {"transcribe": 1},
    ),
    (
        "cat > notes.md <<'EOF'\nuv run bustt-axi not-run.webm\nEOF\n"
        "bustt-axi real.json --remap-only",
        {"remap-only": 1},
    ),
    ('git commit -m "subject\nuv run bustt-axi not-run.webm"', {}),
    (
        'git commit -m "subject\ncat <<EOF\nuv run bustt-axi not-run.webm"\nbustt-axi real.webm',
        {"transcribe": 1},
    ),
    ('grep foo <<< "text"\nuv run bustt-axi in.webm', {"transcribe": 1}),
    ('cat <<< "bustt-axi not-run.webm"\nbustt-axi real.webm', {"transcribe": 1}),
    (
        "printf '%s\\n' $'It\\'s fine'\ncat <<EOF\n"
        "uv run bustt-axi not-run.webm\nEOF\nbustt-axi real.webm",
        {"transcribe": 1},
    ),
    ("bustt-axi $'It\\'s fine.webm'", {"transcribe": 1}),
    ("uv run bustt-axi $'a b.webm'", {"transcribe": 1}),
    ("bustt-axi $'x.webm' --inspect-speakers", {"inspect-speakers": 1}),
    ("bash -c \"bustt-axi $'x.webm'\"", {"transcribe": 1}),
    ("echo '' bustt-axi fake.webm", {}),
    ("echo `printf '%s' $'It\\'s fine'` && bustt-axi real.webm", {"transcribe": 1}),
    ("cat > notes.txt <<'EOF'\nend of line \\\nEOF\nbustt-axi real.webm", {"transcribe": 1}),
    ("echo done # step 1\nuv run bustt-axi in.webm", {"transcribe": 1}),
    ("echo $((16#ff))\nbustt-axi real.webm", {"transcribe": 1}),
    ("echo done # && uv run bustt-axi not-run.webm", {}),
    ('git commit -m "$(cat <<\'EOF\'\nbustt-axi fake.webm\nMention "quoted\nEOF\n)"', {}),
    (
        'git commit -m "$(cat <<\'EOF\'\nsay "a\nbustt-axi fake.webm\nsay "b\nEOF\n)"',
        {},
    ),
    ("echo `cat <<EOF\nbustt-axi fake.webm\nEOF\n`", {}),
]


@pytest.mark.parametrize(
    ("agent", "settings_path", "call"),
    [
        ("claude", ".claude/settings.json", _claude_call),
        ("codex", ".codex/hooks.json", _codex_call),
    ],
)
def test_session_end_hook_surfaces_only_workspace_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    agent: str,
    settings_path: str,
    call: Callable[[str], dict],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["test"])
    state = tmp_path / "local"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    settings = tmp_path / settings_path
    settings.parent.mkdir()
    other_end = {"matcher": "other", "hooks": [{"type": "command", "command": "existing"}]}
    old_start = {"hooks": [{"type": "command", "command": "old # bustt-axi workspace home"}]}
    settings.write_text(
        json.dumps({"hooks": {"SessionStart": [old_start], "SessionEnd": [other_end]}}),
        encoding="utf-8",
    )
    setup = ["setup", "hooks", "--agent", agent]
    assert main([*setup, "--status"]) == 0
    assert toon_format.decode(capsys.readouterr().out)["status"] == "repair needed"
    assert main(setup) == 0
    assert toon_format.decode(capsys.readouterr().out)["status"] == "repaired"
    assert not state.exists()

    hooks = json.loads(settings.read_text(encoding="utf-8"))["hooks"]
    end = hooks["SessionEnd"][1]["hooks"][0]["command"]
    start = hooks["SessionStart"][0]["hooks"][0]["command"]
    transcript = tmp_path / "private.jsonl"
    records = [
        call("uv run bustt-axi --api-key private-key private-input.webm"),
        call("/bin/zsh -lc 'bustt-axi private-input.json --inspect-speakers'"),
        call("echo '&& bustt-axi private-input.webm'"),
        call("bustt-axi doctor"),
        {"type": "user", "message": {"content": "bustt-axi private-chat"}},
    ]
    transcript.write_text("bad json\n" + "\n".join(map(json.dumps, records)), encoding="utf-8")
    payload = {"session_id": "private-id", "transcript_path": str(transcript)}
    _capture(end, payload, tmp_path)
    _capture(end, payload, tmp_path)

    result = subprocess.run(start, shell=True, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    sessions = toon_format.decode(result.stdout)["recent_sessions"]
    assert len(sessions) == 1
    assert {key: value for key, value in sessions[0].items() if key != "captured_at"} == {
        "transcribe": 1,
        "inspect-speakers": 1,
        "remap-only": 0,
    }
    db = state / "bustt-axi/sessions.sqlite3"
    assert b"private-" not in db.read_bytes()
    assert os.stat(db.parent).st_mode & 0o077 == 0

    workspace = tmp_path / "another"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    assert main(["context"]) == 0
    assert toon_format.decode(capsys.readouterr().out)["recent_sessions"] == 0
    monkeypatch.chdir(tmp_path)
    assert main([*setup, "--uninstall"]) == 0
    assert json.loads(settings.read_text(encoding="utf-8"))["hooks"] == {"SessionEnd": [other_end]}


@pytest.mark.parametrize(("record", "expected"), _CODEX_ROW_CASES)
def test_codex_rollout_rows_are_captured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    record: dict,
    expected: dict[str, int],
) -> None:
    from butts_cli.sessionlog import capture_session

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    transcript = tmp_path / "rollout.jsonl"
    transcript.write_text(json.dumps(record), encoding="utf-8")
    payload = {"session_id": "codex", "transcript_path": str(transcript)}
    capture_session(BytesIO(json.dumps(payload).encode()), tmp_path)

    assert main(["context"]) == 0
    assert _counts(capsys) == expected


@pytest.mark.parametrize(("command", "expected"), _WRAPPED_COMMAND_CASES)
def test_wrapped_invocations_are_captured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    expected: dict[str, int],
) -> None:
    from butts_cli.sessionlog import capture_session

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    payload = {"session_id": "wrapped", "commands": [command]}
    capture_session(BytesIO(json.dumps(payload).encode()), tmp_path)

    assert main(["context"]) == 0
    assert _counts(capsys) == expected


def test_session_history_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    from butts_cli.sessionlog import capture_session, recent_sessions

    for session in range(55):
        payload = {"session_id": str(session), "commands": ["bustt-axi --remap-only private.json"]}
        capture_session(BytesIO(json.dumps(payload).encode()), tmp_path)
    db = tmp_path / "bustt-axi/sessions.sqlite3"
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM sessions").fetchone() == (50,)
    recent = recent_sessions(tmp_path)
    assert len(recent) == 5
    assert all(session["remap-only"] == 1 for session in recent)


def test_missing_or_unrelated_session_payload_does_not_create_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from butts_cli.sessionlog import capture_session

    state = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    for payload in (
        b"not JSON",
        b'{"session_id":"missing","transcript_path":"gone.jsonl"}',
        b'{"session_id":"unrelated","commands":["echo bustt-axi input.webm"]}',
    ):
        capture_session(BytesIO(payload), tmp_path)
    assert not state.exists()


@pytest.mark.skipif(not shutil.which("node"), reason="Node is needed to execute the plugin")
def test_opencode_idle_captures_and_uninstall_removes_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["test"])
    setup = ["setup", "hooks", "--agent", "opencode"]
    assert main(setup) == 0
    capsys.readouterr()
    plugin = tmp_path / ".opencode/plugins/bustt-axi.js"
    runner = tmp_path / "runner.mjs"
    runner.write_text(
        """
import { spawnSync } from "node:child_process"
import { readFileSync } from "node:fs"

const source = readFileSync(process.argv[2]).toString("base64")
const { BusttAxi } = await import("data:text/javascript;base64," + source)
// Adapter for the Bun shell boundary. Run the generated command with its actual stdin.
function shell(parts, command, input) {
  if (parts[0] !== "sh -c ") throw Error("Unexpected shell command")
  return {
    cwd(directory) { this.directory = directory; return this },
    quiet() { return this },
    async nothrow() {
      const result = spawnSync("sh", ["-c", command], {
        cwd: this.directory, input: input ? await input.text() : "", encoding: "utf8"
      })
      if (result.status !== 0) throw Error(result.stderr)
      return { exitCode: result.status, text: () => result.stdout }
    },
  }
}
const hooks = await BusttAxi({ $: shell, directory: process.cwd() })
await hooks["tool.execute.after"]({
  tool: "bash", sessionID: "one", args: { command: "bustt-axi --remap-only local.json" }
})
await hooks.event({ event: { type: "session.idle", properties: { sessionID: "two" } } })
const before = { system: [] }
await hooks["experimental.chat.system.transform"]({}, before)
if (!before.system[0].includes("recent_sessions: 0")) throw Error("Captured the wrong session")
await hooks.event({ event: { type: "session.idle", properties: { sessionID: "one" } } })
await hooks.event({ event: { type: "session.deleted", properties: { info: { id: "one" } } } })
const after = { system: [] }
await hooks["experimental.chat.system.transform"]({}, after)
process.stdout.write(after.system[0])
""",
        encoding="utf-8",
    )
    result = subprocess.run(["node", runner, plugin], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    sessions = toon_format.decode(result.stdout)["recent_sessions"]
    assert len(sessions) == 1
    assert sessions[0]["remap-only"] == 1
    assert main([*setup, "--status"]) == 0
    assert toon_format.decode(capsys.readouterr().out)["status"] == "installed"
    assert main([*setup, "--uninstall"]) == 0
    assert not plugin.exists()
