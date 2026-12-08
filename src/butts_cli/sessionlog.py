"""Summarize shell tool invocations from opt-in local session hooks."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from .invocations import command_modes, tool_commands
from .models import PROG

_HISTORY_LIMIT = 50
_RECENT_LIMIT = 5
_PAYLOAD_LIMIT = 1024 * 1024
_TRANSCRIPT_LIMIT = 4 * 1024 * 1024
_MODES = ("transcribe", "inspect-speakers", "remap-only")


def _key(value: str) -> str:
    return hashlib.sha256(os.fsencode(value)).hexdigest()


def _database() -> Path:
    state_dir = os.environ.get("XDG_STATE_HOME")
    root = (
        Path(state_dir)
        if state_dir and Path(state_dir).is_absolute()
        else (Path.home() / ".local/state")
    )
    return root / PROG / "sessions.sqlite3"


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _transcript_commands(path: Path) -> Iterator[str]:
    """Read a bounded tail from a regular JSONL file and extract shell calls only."""
    if not path.is_file():
        return
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode):
            return
        offset = max(0, info.st_size - _TRANSCRIPT_LIMIT)
        file.seek(max(0, offset - 1))
        data = file.read(_TRANSCRIPT_LIMIT + bool(offset))
    if offset:
        data = data.partition(b"\n")[2]
    for line in data.splitlines():
        try:
            row = _object(json.loads(line))
            if row.get("type") == "assistant":
                content = _object(row.get("message")).get("content")
                if isinstance(content, list):
                    for item in content:
                        tool = _object(item)
                        if tool.get("type") == "tool_use" and tool.get("name") == "Bash":
                            command = _object(tool.get("input")).get("command")
                            if isinstance(command, str):
                                yield command
            if row.get("type") == "response_item":
                yield from tool_commands(_object(row.get("payload")))
        except (ValueError, RecursionError, TypeError):
            continue


def _record(cwd: Path, session_id: str, counts: Counter[str]) -> None:
    database = _database()
    database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if database.parent.is_symlink() or database.is_symlink():
        return
    if database.parent.stat().st_mode & 0o077:
        return
    with closing(sqlite3.connect(database, timeout=0.2)) as connection, connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS sessions (workspace TEXT, session TEXT, "
            "ended TEXT, counts TEXT, PRIMARY KEY (workspace, session))"
        )
        connection.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?) "
            "ON CONFLICT(workspace, session) DO UPDATE SET ended = excluded.ended, "
            "counts = excluded.counts WHERE sessions.counts != excluded.counts",
            (
                _key(str(cwd.resolve())),
                _key(session_id),
                datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                json.dumps(counts, sort_keys=True),
            ),
        )
        connection.execute(
            "DELETE FROM sessions WHERE rowid IN "
            "(SELECT rowid FROM sessions ORDER BY ended DESC, rowid DESC LIMIT -1 OFFSET ?)",
            (_HISTORY_LIMIT,),
        )


def capture_session(stream: BinaryIO, cwd: Path) -> None:
    """Accept a hook payload and silently skip unavailable or unrelated activity."""
    try:
        data = stream.read(_PAYLOAD_LIMIT + 1)
        if len(data) > _PAYLOAD_LIMIT:
            return
        payload = _object(json.loads(data))
        session_id = payload.get("session_id")
        if not isinstance(session_id, str) or not session_id or len(session_id) > 256:
            return
        transcript = payload.get("transcript_path")
        commands = payload.get("commands")
        if isinstance(transcript, str) and transcript:
            source = _transcript_commands(cwd / transcript)
        elif isinstance(commands, list):
            source = (command for command in commands if isinstance(command, str))
        else:
            return
        counts = Counter(mode for command in source for mode in command_modes(command))
        if counts:
            _record(cwd, session_id, counts)
    except (OSError, ValueError, RecursionError, sqlite3.Error):
        return


def recent_sessions(cwd: Path) -> list[dict[str, object]]:
    """Return bounded summaries for the current workspace without creating state."""
    database = _database()
    try:
        mode = database.stat().st_mode
    except FileNotFoundError:
        return []
    if not stat.S_ISREG(mode):
        raise OSError("Session history is not a regular file.")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=0.2)) as db:
        rows = db.execute(
            "SELECT ended, counts FROM sessions WHERE workspace = ? "
            "ORDER BY ended DESC, rowid DESC LIMIT ?",
            (_key(str(cwd.resolve())), _RECENT_LIMIT),
        )
        return [
            {"captured_at": ended, **{mode: counts.get(mode, 0) for mode in _MODES}}
            for ended, value in rows
            for counts in [_object(json.loads(value))]
        ]


def session_history_fields(cwd: Path) -> dict[str, object]:
    """Render populated, empty, and unavailable history for the context views."""
    try:
        sessions = recent_sessions(cwd)
    except (OSError, ValueError, sqlite3.Error):
        return {"recent_sessions_warning": "Session history could not be read."}
    return {"recent_sessions": sessions or 0}
