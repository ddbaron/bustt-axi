"""Recognize bustt-axi invocations in captured shell commands and Codex rows."""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Iterator
from pathlib import Path

from .models import PROG

_COMMAND_LIMIT = 16 * 1024
_SHELLS = {"bash", "sh", "zsh", "dash"}
_SHELL_TOOLS = {"shell", "exec_command", "functions.exec_command"}
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_EXEC_CALL = re.compile(r"(?<![\w$.])tools\.exec_command\b")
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


def _heredoc_delimiters(
    line: str, quote: str = "", substitution: bool = False
) -> tuple[list[tuple[str, bool]], str, bool, bool]:
    """Return delimiters, quote and substitution state, and any hidden heredoc."""
    delimiters: list[tuple[str, bool]] = []
    arithmetic = 0
    ambiguous = False
    index = 0
    while index < len(line):
        char = line[index]
        if quote:
            if char == "\\" and quote != "'":
                index += 2
                continue
            if char == quote[-1]:
                quote = ""
                substitution = False
                index += 1
                continue
            if quote == '"' and char == "$" and line.startswith("$(", index):
                substitution = True
            if substitution and line.startswith("<<", index):
                if not line.startswith("<<<", index):
                    ambiguous = True
            index += 1
            continue
        if char == "$" and line.startswith("$'", index):
            quote = "$'"
            substitution = False
            index += 2
            continue
        if char in "'\"`":
            quote = char
            substitution = char == "`"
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
    return delimiters, quote, substitution, ambiguous


def _without_heredocs(command: str) -> str | None:
    """Remove heredoc bodies, returning None when quoting hides a heredoc."""
    lines = command.splitlines()
    kept: list[str] = []
    quote = ""
    substitution = False
    index = 0
    while index < len(lines):
        line = lines[index]
        kept.append(line)
        pending, quote, substitution, ambiguous = _heredoc_delimiters(line, quote, substitution)
        if ambiguous:
            return None
        if pending:
            quote = ""
            substitution = False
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


def _mask_ansi_c(command: str) -> str:
    """Replace shell ANSI-C quoted strings with opaque empty words."""
    result: list[str] = []
    quote = ""
    index = 0
    while index < len(command):
        char = command[index]
        if quote:
            if char == "\\" and quote != "'":
                result.append(command[index : index + 2])
                index += 2
                continue
            if char == quote[-1]:
                quote = ""
            result.append(char)
            index += 1
            continue
        if char == "$" and command.startswith("$'", index):
            closing = index + 2
            while closing < len(command):
                if command[closing] == "\\":
                    closing += 2
                    continue
                if command[closing] == "'":
                    closing += 1
                    break
                closing += 1
            result.append("''")
            index = closing
            continue
        if char in "'\"":
            quote = char
        result.append(char)
        index += 1
    return "".join(result)


def _tokenize(command: str) -> list[str] | None:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        return None


def command_modes(command: str, depth: int = 0) -> Iterator[str]:
    """Recognize direct invocations and the common shell and uv wrappers."""
    if not command or len(command) > _COMMAND_LIMIT or depth > 2:
        return
    command = _without_heredocs(command)
    if command is None:
        return
    command = _without_comments(command)
    tokens = _tokenize(_mask_ansi_c(command).replace("\\\n", ""))
    if tokens is None:
        return
    start = 0
    for index, token in enumerate([*tokens, ";"]):
        stripped = token.strip("\n")
        if stripped in {";", "&&", "||", "|", "&"} or (token and not stripped):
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
            yield from command_modes(tokens[2], depth + 1)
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


def _after_colon(source: str, index: int) -> tuple[str | None, int]:
    """Parse a colon and static literal value, returning the value and end offset."""
    while index < len(source) and source[index] in " \t\r\n":
        index += 1
    if index >= len(source) or source[index] != ":":
        return None, index
    index += 1
    while index < len(source) and source[index] in " \t\r\n":
        index += 1
    if index < len(source) and source[index] in "\"'`":
        return _literal(source, index)
    return None, index


def _command_argument(source: str, start: int) -> tuple[str | None, int]:
    """Return the top-level static cmd value of one exec_command argument object."""
    command = None
    depth = 0
    index = start + 1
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
            key, index = _literal(source, index)
            if depth == 0 and key == "cmd":
                value, index = _after_colon(source, index)
                if value:
                    command = value
            continue
        if char in "{([":
            depth += 1
            index += 1
            continue
        if char in "})]":
            if depth == 0:
                return command, index + 1
            depth -= 1
            index += 1
            continue
        if depth == 0 and (char.isalpha() or char in "_$"):
            end = index + 1
            while end < len(source) and (source[end].isalnum() or source[end] in "_$"):
                end += 1
            if source[index:end] == "cmd":
                value, index = _after_colon(source, end)
                if value:
                    command = value
                continue
            index = end
            continue
        index += 1
    return command, len(source)


def _literal_commands(source: str) -> Iterator[str]:
    """Yield static cmd literals from direct tools.exec_command calls."""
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
        match = _EXEC_CALL.match(source, index)
        if match is None:
            index += 1
            continue
        index = match.end()
        while index < len(source) and source[index] in " \t\r\n":
            index += 1
        if index >= len(source) or source[index] != "(":
            continue
        index += 1
        while index < len(source) and source[index] in " \t\r\n":
            index += 1
        if index >= len(source) or source[index] != "{":
            continue
        command, index = _command_argument(source, index)
        if command:
            yield command


def tool_commands(tool: dict) -> Iterator[str]:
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
            data = json.loads(arguments)
        except (ValueError, RecursionError):
            return
        if not isinstance(data, dict):
            return
        command = data.get("command")
        if command is None:
            command = data.get("cmd")
        if isinstance(command, str):
            yield command
        elif isinstance(command, list) and command:
            if all(isinstance(item, str) for item in command):
                yield shlex.join(command)
