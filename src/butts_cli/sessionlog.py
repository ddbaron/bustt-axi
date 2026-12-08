"""Summarize shell tool invocations from opt-in local session hooks."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import sqlite3
import stat
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from .models import PROG

_HISTORY_LIMIT = 50
_RECENT_LIMIT = 5
_PAYLOAD_LIMIT = 1024 * 1024
_TRANSCRIPT_LIMIT = 4 * 1024 * 1024
_COMMAND_LIMIT = 16 * 1024
_MODES = ("transcribe", "inspect-speakers", "remap-only")
_SHELLS = {"bash", "sh", "zsh", "dash"}
_SHELL_TOOLS = {"shell", "exec_command", "functions.exec_command"}
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_CMD_LITERAL = re.compile(r"(?<![\w$.])cmd\s*:\s*")
_JS_ESCAPES = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v"}
_ENV_VALUE_OPTIONS = {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}
_UV_VALUE_OPTIONS = {
    "-p",
    "--python",
    "-w",
    "--with",
    "--with-editable",
    "--with-requirements",
    "--extra",
    "--no-extra",
    "--group",
    "--no-group",
    "--only-group",
    "--package",
    "--env-file",
    "--directory",
    "--project",
    "--config-file",
    "--index",
    "--default-index",
    "-i",
    "--index-url",
    "--extra-index-url",
    "-f",
    "--find-links",
    "--python-platform",
    "--color",
    "-C",
    "--config-setting",
    "--cache-dir",
}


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


def _heredoc_delimiters(line: str, quote: str = "") -> tuple[list[tuple[str, bool]], str]:
    """Return the heredoc delimiters opened on one command line and any open quote."""
    delimiters: list[tuple[str, bool]] = []
    arithmetic = 0
    index = 0
    while index < len(line):
        char = line[index]
        if quote:
            if char == "\\" and quote != "'":
                index += 2
                continue
            if char == quote[-1]:
                quote = ""
            index += 1
            continue
        if char == "$" and line.startswith("$'", index):
            quote = "$'"
            index += 2
            continue
        if char in "'\"`":
            quote = char
            index += 1
            continue
        if char == "\\":
            index += 2
            continue
        if char == "#" and (index == 0 or line[index - 1] in " \t;&|()<>"):
            break
        if line.startswith("$((", index) or (
            line.startswith("((", index) and (index == 0 or line[index - 1] in " \t;&|")
        ):
            arithmetic += 1
            index += 2
            continue
        if arithmetic:
            if char == "(":
                arithmetic += 1
            elif char == ")":
                arithmetic -= 1
            index += 1
            continue
        if line.startswith("<<<", index):
            index += 3
            continue
        if not line.startswith("<<", index):
            index += 1
            continue
        index += 2
        strip_tabs = line.startswith("-", index)
        if strip_tabs:
            index += 1
        while index < len(line) and line[index] in " \t":
            index += 1
        if index >= len(line):
            break
        if line[index] in "'\"":
            closing = line.find(line[index], index + 1)
            if closing < 0:
                break
            delimiter, index = line[index + 1 : closing], closing + 1
        else:
            start = index
            if line[index] == "\\":
                index += 1
            while index < len(line) and line[index] not in " \t;&|<>()":
                index += 1
            delimiter = line[start:index].lstrip("\\")
        if delimiter:
            delimiters.append((delimiter, strip_tabs))
    return delimiters, quote


def _without_heredocs(command: str) -> str:
    """Remove heredoc bodies so their text is not treated as shell commands."""
    lines = command.splitlines()
    kept: list[str] = []
    quote = ""
    index = 0
    while index < len(lines):
        line = lines[index]
        kept.append(line)
        pending, quote = _heredoc_delimiters(line, quote)
        if pending:
            quote = ""
        index += 1
        while pending:
            delimiter, strip_tabs = pending.pop(0)
            while index < len(lines):
                body = lines[index]
                index += 1
                if (body.lstrip("\t") if strip_tabs else body) == delimiter:
                    break
    return "\n".join(kept)


def _without_comments(command: str) -> str:
    """Remove shell comments while preserving command line boundaries."""
    kept: list[str] = []
    quote = ""
    for line in command.splitlines():
        index = 0
        while index < len(line):
            char = line[index]
            if quote:
                if char == "\\" and quote != "'":
                    index += 2
                    continue
                if char == quote[-1]:
                    quote = ""
                index += 1
                continue
            if char == "$" and line.startswith("$'", index):
                quote = "$'"
                index += 2
                continue
            if char in "'\"`":
                quote = char
                index += 1
                continue
            if char == "\\":
                index += 2
                continue
            if char == "#" and (index == 0 or line[index - 1] in " \t;&|()<>"):
                line = line[:index]
                break
            index += 1
        kept.append(line)
    return "\n".join(kept)


def _tokenize(command: str) -> list[str] | None:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        return None


def _command_tokens(command: str) -> list[str]:
    """Tokenize a script, skipping only lines with malformed quoting."""
    tokens = _tokenize(command)
    if tokens is not None:
        return tokens
    tokens = []
    for line in command.splitlines():
        line_tokens = _tokenize(line)
        if line_tokens:
            tokens.extend([*line_tokens, "\n"])
    return tokens


def _command_modes(command: str, depth: int = 0) -> Iterator[str]:
    """Recognize direct invocations and the common shell and uv wrappers."""
    if not command or len(command) > _COMMAND_LIMIT or depth > 2:
        return
    command = _without_comments(_without_heredocs(command))
    tokens = _command_tokens(command.replace("\\\n", ""))
    start = 0
    for index, token in enumerate([*tokens, ";"]):
        if token.strip("\n") in {"", ";", "&&", "||", "|", "&"}:
            yield from _invocation_modes(tokens[start:index], depth)
            start = index + 1


def _without_options(tokens: list[str], values: set[str]) -> list[str]:
    """Skip leading options, including separate values for value-taking options."""
    tokens = list(tokens)
    while tokens and tokens[0].startswith("-"):
        option = tokens.pop(0)
        if option == "--":
            break
        if option in values and tokens:
            tokens.pop(0)
    return tokens


def _invocation_modes(tokens: list[str], depth: int) -> Iterator[str]:
    while tokens and _ASSIGNMENT.match(tokens[0]):
        tokens.pop(0)
    if tokens and Path(tokens[0]).name == "env":
        tokens = _without_options(tokens[1:], _ENV_VALUE_OPTIONS)
        while tokens and _ASSIGNMENT.match(tokens[0]):
            tokens.pop(0)
    if not tokens:
        return
    executable = Path(tokens[0]).name
    if executable in _SHELLS and len(tokens) >= 3:
        if tokens[1] in {"-c", "-lc", "-cl"}:
            yield from _command_modes(tokens[2], depth + 1)
        return
    if executable == "uv" and tokens[1:2] == ["run"]:
        tokens = _without_options(tokens[2:], _UV_VALUE_OPTIONS)
    elif executable == "uvx":
        tokens = _without_options(tokens[1:], _UV_VALUE_OPTIONS | {"--from"})
    if not tokens or Path(tokens[0]).name != PROG:
        return
    args = tokens[1:]
    options = args[: args.index("--")] if "--" in args else args
    if not args or args[0] in {"context", "setup", "doctor"}:
        return
    if {"-h", "--help", "-v", "-V", "--version"}.intersection(options):
        return
    for mode in ("inspect-speakers", "remap-only"):
        if f"--{mode}" in options:
            yield mode
            return
    if args != ["--full"]:
        yield "transcribe"


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _literal(source: str, start: int) -> tuple[str | None, int]:
    """Decode one static JavaScript string literal and return its end offset."""
    quote = source[start]
    characters: list[str] = []
    dynamic = False
    index = start + 1
    while index < len(source):
        char = source[index]
        if char == quote:
            return (None if dynamic else "".join(characters)), index + 1
        if char == "\\" and index + 1 < len(source):
            escaped = source[index + 1]
            if escaped == "u" and index + 6 <= len(source):
                try:
                    value = chr(int(source[index + 2 : index + 6], 16))
                except ValueError:
                    dynamic = True
                else:
                    if dynamic or len(characters) >= _COMMAND_LIMIT:
                        dynamic = True
                    else:
                        characters.append(value)
                index += 6
                continue
            if dynamic or len(characters) >= _COMMAND_LIMIT:
                dynamic = True
            else:
                characters.append(_JS_ESCAPES.get(escaped, escaped))
            index += 2
            continue
        if quote == "`" and char == "$" and source.startswith("${", index):
            dynamic = True
            index += 2
            continue
        if dynamic or len(characters) >= _COMMAND_LIMIT:
            dynamic = True
        else:
            characters.append(char)
        index += 1
    return None, len(source)


def _literal_commands(source: str) -> Iterator[str]:
    """Yield top-level static cmd literals from a Codex exec program."""
    index = 0
    while index < len(source):
        if source.startswith("//", index):
            newline = source.find("\n", index + 2)
            index = len(source) if newline < 0 else newline + 1
            continue
        if source.startswith("/*", index):
            closing = source.find("*/", index + 2)
            index = len(source) if closing < 0 else closing + 2
            continue
        char = source[index]
        if char in "\"'`":
            _, index = _literal(source, index)
            continue
        match = _CMD_LITERAL.match(source, index)
        if match is None:
            index += 1
            continue
        index = match.end()
        if index < len(source) and source[index] in "\"'`":
            command, index = _literal(source, index)
            if command:
                yield command


def _tool_commands(tool: dict) -> Iterator[str]:
    """Yield shell commands from one Codex tool row."""
    name = tool.get("name")
    if tool.get("type") == "custom_tool_call" and name == "exec":
        source = tool.get("input")
        if isinstance(source, str):
            yield from _literal_commands(source)
    if tool.get("type") == "function_call" and name in _SHELL_TOOLS:
        arguments = tool.get("arguments")
        if not isinstance(arguments, str):
            return
        try:
            data = _object(json.loads(arguments))
        except (ValueError, RecursionError):
            return
        command = data.get("command")
        if command is None:
            command = data.get("cmd")
        if isinstance(command, str):
            yield command
        elif isinstance(command, list) and command:
            if all(isinstance(item, str) for item in command):
                yield shlex.join(command)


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
                yield from _tool_commands(_object(row.get("payload")))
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
        counts = Counter(mode for command in source for mode in _command_modes(command))
        if counts:
            _record(cwd, session_id, counts)
    except (OSError, ValueError, RecursionError, sqlite3.Error):
        return


def recent_sessions(cwd: Path) -> list[dict[str, object]]:
    """Return bounded summaries for the current workspace without creating state."""
    try:
        database = _database()
        if not database.is_file():
            return []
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
    except (OSError, ValueError, sqlite3.Error):
        return []
