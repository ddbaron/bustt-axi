"""Core data structures, constants, and error types for bustt-axi."""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

PROG = "bustt-axi"
ALLOWED_EXTENSIONS = {".webm", ".mp4", ".mp3", ".m4a", ".wav"}
AUDIO_PREPROCESS_BITRATE = "32k"
AUDIO_PREPROCESS_SUFFIX = "_audio.webm"
CACHE_DIR_NAME = ".butts-cache"
CACHE_VERSION = 2
CHUNK_OVERLAP_SECONDS = 1.5
MIN_CHUNK_CORE_SECONDS = 1.0
SEGMENT_OVERLAP_TOLERANCE = 0.3

OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TRANSCRIPTION_MODEL = "gpt-4o-transcribe-diarize"
DEFAULT_OPENAI_CHUNKING_STRATEGY = "auto"
DEFAULT_RESPONSE_FORMAT = "diarized_json"
VERBOSE_RESPONSE_FORMAT = "verbose_json"
DEFAULT_MAX_CHUNK_MB = 24
DEFAULT_MAX_CHUNK_SECONDS = 1200.0
FAST_MAX_CHUNK_SECONDS = 600.0
OPENAI_RATE_PER_MINUTE_USD = 0.006

LOCAL_DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
LOCAL_DEFAULT_MODEL = "tdt-0.6b-v3-f16"
LOCAL_DEFAULT_MAX_CHUNK_MB = 15
LOCAL_DEFAULT_MAX_CHUNK_SECONDS = 90.0
UNLABELLED_SPEAKER = "SPEAKER_0"


class ExitCode(IntEnum):
    """AXI-compliant CLI exit codes."""

    OK = 0
    FAILURE = 1
    USAGE = 2


class CliError(Exception):
    """Structured error rendered as TOON on stdout."""

    def __init__(self, exit_code: ExitCode, message: str, help_line: str) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.message = message
        self.help_line = help_line


def usage_error(message: str, help_line: str) -> CliError:
    """Create a usage error (exit code 2)."""

    return CliError(ExitCode.USAGE, message, help_line)


def failure(message: str, help_line: str) -> CliError:
    """Create a runtime/operational failure (exit code 1)."""

    return CliError(ExitCode.FAILURE, message, help_line)


def parse_non_negative_number(
    value: Any,
    field: str,
    *,
    default: float | None = None,
    hint: str,
) -> float:
    """Parse a non-negative numeric field from an external record."""

    if value is None:
        if default is not None:
            return default
        raise failure(
            f"{field} must be a non-negative number, got {value!r}.",
            hint,
        )
    number: float | None = None
    try:
        if not isinstance(value, bool):
            number = float(value)
    except (OverflowError, TypeError, ValueError):
        number = None
    if number is None or not math.isfinite(number) or number < 0:
        raise failure(
            f"{field} must be a non-negative number, got {value!r}.",
            hint,
        )
    return number


@dataclass
class ChunkInfo:
    """Represents a single audio chunk."""

    path: Path
    start: float
    end: float


@dataclass
class ChunkPlan:
    """Holds chunking information for a source file."""

    source: Path
    chunks: list[ChunkInfo]
    temp_dir: Path | None = None

    def cleanup(self) -> None:
        """Remove any temporary chunk directory."""

        if self.temp_dir and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)


@dataclass
class Segment:
    """A single transcript segment."""

    speaker: str
    start: float
    end: float
    text: str
    raw_speaker: str | None = None
    chunk_index: int | None = None


@dataclass
class SpeakerWindow:
    """Speaker labels that apply to a time window."""

    start: float
    end: float
    mapping: dict[str, str]


@dataclass
class SpeakerMap:
    """Speaker label mapping for global, chunk, and time-window corrections."""

    raw: Any
    global_map: dict[str, str]
    chunk_maps: dict[int, dict[str, str]]
    windows: list[SpeakerWindow]


@dataclass
class ChunkTranscript:
    """Transcription result for a chunk."""

    chunk: ChunkInfo
    segments: list[Segment]
    language: str | None = None
    cached: bool = False


@dataclass(frozen=True)
class BackendConfig:
    """Resolved transcription backend settings."""

    name: str
    base_url: str
    transcriptions_url: str
    model: str
    api_key: str = field(repr=False)
    diarize: bool
    rate_per_minute_usd: float
    max_chunk_mb: int
    max_chunk_seconds: float
    require_api_key: bool
    config_path: str | None = None

    @property
    def response_format(self) -> str:
        """Return the API response_format for this backend."""

        return DEFAULT_RESPONSE_FORMAT if self.diarize else VERBOSE_RESPONSE_FORMAT

    @property
    def chunking_strategy(self) -> str | None:
        """Return the OpenAI chunking_strategy when diarizing."""

        return DEFAULT_OPENAI_CHUNKING_STRATEGY if self.diarize else None
