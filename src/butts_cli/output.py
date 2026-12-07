"""Shared TOON output boundary and stderr diagnostic logging."""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from typing import BinaryIO

import toon_format

from .models import CliError

REDACTED = "[REDACTED]"


def _redact_text(text: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    return text


def redact(value: object, secrets: tuple[str, ...]) -> object:
    """Replace every non-empty secret occurrence in strings, including keys."""

    if not secrets:
        return value
    if isinstance(value, str):
        return _redact_text(value, secrets)
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, tuple):
        return [redact(item, secrets) for item in value]
    if isinstance(value, dict):
        return {
            (_redact_text(key, secrets) if isinstance(key, str) else key): redact(item, secrets)
            for key, item in value.items()
        }
    return value


def encode_document(document: Mapping[str, object], secrets: tuple[str, ...] = ()) -> bytes:
    """Encode a JSON-shaped document as redacted TOON plus a trailing newline."""

    redacted = redact(dict(document), secrets)
    text = toon_format.encode(redacted)
    return (text + "\n").encode("utf-8", "backslashreplace")


def error_document(error: CliError) -> dict[str, object]:
    """Return the canonical AXI error document."""

    return {"error": error.message, "help": error.help_line}


def write_document(
    document: Mapping[str, object],
    stream: BinaryIO | None = None,
    secrets: tuple[str, ...] = (),
) -> None:
    """Write a TOON document to stdout (or the provided binary stream)."""

    target = sys.stdout.buffer if stream is None else stream
    target.write(encode_document(document, secrets))
    target.flush()


def write_error(
    error: CliError,
    stream: BinaryIO | None = None,
    secrets: tuple[str, ...] = (),
) -> int:
    """Write a structured error document to stdout and return its exit code."""

    write_document(error_document(error), stream=stream, secrets=secrets)
    return int(error.exit_code)


def write_version(version: str, stream: BinaryIO | None = None) -> None:
    """Write the bare CLI version to stdout."""

    target = sys.stdout.buffer if stream is None else stream
    target.write(f"{version}\n".encode())
    target.flush()


def log_verbose(verbose: bool, message: str) -> None:
    """Write verbose progress logs to stderr so stdout remains structured TOON."""

    if verbose:
        print(message, file=sys.stderr, flush=True)


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds for user-facing logs and summaries."""

    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remaining_seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{remaining_seconds:04.1f}s"
    hours, remaining_minutes = divmod(minutes, 60)
    return f"{int(hours)}h{int(remaining_minutes):02d}m{remaining_seconds:04.1f}s"


def format_snippet(text: str, max_chars: int = 80) -> str:
    """Format a short text snippet for speaker inspection."""

    snippet = re.sub(r"\s+", " ", text).strip()
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 1].rstrip() + "…"
    return snippet
