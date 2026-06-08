"""Command-line interface for the butts transcription tool."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import requests
from requests import Response
from requests.exceptions import RequestException

ALLOWED_EXTENSIONS = {".webm", ".mp4", ".mp3", ".m4a", ".wav"}
AUDIO_PREPROCESS_BITRATE = "32k"
AUDIO_PREPROCESS_SUFFIX = "_audio.webm"
CACHE_DIR_NAME = ".butts-cache"
CACHE_VERSION = 1
CHUNK_OVERLAP_SECONDS = 1.5
DEFAULT_MAX_CHUNK_SECONDS = 1200.0
DEFAULT_OPENAI_CHUNKING_STRATEGY = "auto"
DEFAULT_RESPONSE_FORMAT = "diarized_json"
DEFAULT_TRANSCRIPTION_MODEL = "gpt-4o-transcribe-diarize"
MIN_CHUNK_CORE_SECONDS = 1.0
SEGMENT_OVERLAP_TOLERANCE = 0.3


def _log(verbose: bool, message: str) -> None:
    """Print a message when verbose logging is enabled."""

    if verbose:
        print(message, flush=True)


def _emit(message: str) -> None:
    """Print command output immediately."""

    print(message, flush=True)


def _format_elapsed(seconds: float) -> str:
    """Format elapsed seconds for user-facing summaries."""

    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remaining_seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{remaining_seconds:04.1f}s"
    hours, remaining_minutes = divmod(minutes, 60)
    return f"{int(hours)}h{int(remaining_minutes):02d}m{remaining_seconds:04.1f}s"


def _format_snippet(text: str, max_chars: int = 80) -> str:
    """Format a short text snippet for speaker inspection."""

    snippet = re.sub(r"\s+", " ", text).strip()
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 1].rstrip() + "…"
    return snippet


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
    chunks: List[ChunkInfo]
    temp_dir: Path | None = None

    def cleanup(self) -> None:
        """Remove any temporary chunk directory."""

        if self.temp_dir and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)


@dataclass
class Segment:
    """A single diarized transcript segment."""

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
    mapping: Dict[str, str]


@dataclass
class SpeakerMap:
    """Speaker label mapping for global, chunk, and time-window corrections."""

    raw: Any
    global_map: Dict[str, str]
    chunk_maps: Dict[int, Dict[str, str]]
    windows: List[SpeakerWindow]


@dataclass
class ChunkTranscript:
    """Transcription result for a chunk."""

    chunk: ChunkInfo
    segments: List[Segment]
    language: str | None = None
    cached: bool = False


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI."""

    parser = argparse.ArgumentParser(
        prog="butts",
        description=(
            "Generate diarized English transcripts for .webm and .mp4 files using "
            "OpenAI's gpt-4o-transcribe-diarize model."
        ),
    )

    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="One or more audio/video files to transcribe (.webm, .mp4, .mp3, .m4a, .wav).",
    )

    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("transcripts"),
        help="Directory where transcripts will be written (default: ./transcripts).",
    )

    parser.add_argument(
        "--format",
        choices=("json", "txt", "json+txt"),
        default="json",
        help="Output format (json, txt, or json+txt for both; default: json).",
    )

    parser.add_argument(
        "--chunking",
        choices=("auto", "none"),
        default="auto",
        help="Chunk large files automatically or disable chunking (default: auto).",
    )

    parser.add_argument(
        "--max-chunk-mb",
        type=int,
        default=24,
        help="Target chunk size in megabytes when chunking is enabled (default: 24).",
    )

    parser.add_argument(
        "--max-chunk-seconds",
        type=float,
        default=DEFAULT_MAX_CHUNK_SECONDS,
        help="Maximum chunk duration in seconds when chunking is enabled (default: 1200).",
    )

    parser.add_argument(
        "--preprocess-audio",
        choices=("auto", "always", "never"),
        default="auto",
        help=(
            "Extract compressed mono audio before chunking/transcription: auto for "
            "video inputs or large files, always, or never (default: auto)."
        ),
    )

    parser.add_argument(
        "--large-file-strategy",
        choices=("quality", "fast", "legacy"),
        default="quality",
        help=(
            "Preset for large-file behavior: quality (default), fast, or legacy. "
            "Explicit chunk/preprocess flags override the preset."
        ),
    )

    parser.add_argument(
        "--speaker-map",
        type=Path,
        help="Path to a JSON file that maps speaker IDs to human-friendly names.",
    )

    parser.add_argument(
        "--apply-speaker-map",
        action="store_true",
        help="Apply names from --speaker-map directly to the output segments.",
    )

    parser.add_argument(
        "--remap-only",
        action="store_true",
        help="Remap existing JSON transcript files with --speaker-map without transcribing.",
    )

    parser.add_argument(
        "--inspect-speakers",
        action="store_true",
        help="Summarize speaker labels in existing JSON transcripts without transcribing.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing transcript files if they already exist.",
    )

    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip processing when the transcript already exists.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging output.",
    )

    return parser


def _argv_has_flag(argv: Sequence[str], flag: str) -> bool:
    """Return whether a CLI flag was explicitly provided."""

    return any(arg == flag or arg.startswith(f"{flag}=") for arg in argv)


def _apply_large_file_strategy(args: argparse.Namespace, argv: Sequence[str]) -> None:
    """Apply preset defaults without overriding explicitly provided flags."""

    if args.large_file_strategy == "quality":
        return

    if args.large_file_strategy == "fast":
        if not _argv_has_flag(argv, "--preprocess-audio"):
            args.preprocess_audio = "auto"
        if not _argv_has_flag(argv, "--chunking"):
            args.chunking = "auto"
        if not _argv_has_flag(argv, "--max-chunk-seconds"):
            args.max_chunk_seconds = 600.0
        return

    if args.large_file_strategy == "legacy":
        if not _argv_has_flag(argv, "--preprocess-audio"):
            args.preprocess_audio = "never"
        if not _argv_has_flag(argv, "--chunking"):
            args.chunking = "auto"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    _apply_large_file_strategy(args, raw_argv)
    return args


def _validate_flags(args: argparse.Namespace) -> None:
    """Validate mutually exclusive flags and value ranges."""

    if not args.inputs:
        raise SystemExit("At least one input file is required.")

    if args.overwrite and args.skip_existing:
        raise SystemExit("Cannot use --overwrite and --skip-existing together.")

    if args.max_chunk_mb <= 0:
        raise SystemExit("--max-chunk-mb must be a positive integer.")

    if args.max_chunk_seconds <= 0:
        raise SystemExit("--max-chunk-seconds must be a positive number.")

    if args.apply_speaker_map and not args.speaker_map:
        raise SystemExit("--apply-speaker-map requires --speaker-map <file>.")

    if args.remap_only and not args.speaker_map:
        raise SystemExit("--remap-only requires --speaker-map <file>.")

    if args.remap_only and args.inspect_speakers:
        raise SystemExit("Cannot use --remap-only and --inspect-speakers together.")


def _ensure_openai_key() -> str:
    """Ensure OPENAI_API_KEY is available in the environment."""

    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENAI_API_KEY environment variable must be set.")
    return key


def _validate_input_files(files: Sequence[Path]) -> None:
    """Ensure input files exist and have supported extensions."""

    for path in files:
        if not path.exists():
            raise SystemExit(f"Input file not found: {path}")

        if not path.is_file():
            raise SystemExit(f"Input path is not a file: {path}")

        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            raise SystemExit(
                f"Unsupported file extension for {path.name}. Allowed: {allowed}."
            )


def _validate_transcript_files(files: Sequence[Path]) -> None:
    """Ensure remap-only inputs are existing JSON transcript files."""

    for path in files:
        if not path.exists():
            raise SystemExit(f"Input transcript not found: {path}")

        if not path.is_file():
            raise SystemExit(f"Input transcript path is not a file: {path}")

        if path.suffix.lower() != ".json":
            raise SystemExit(
                f"Unsupported transcript extension for {path.name}. Allowed: .json."
            )


def _normalize_speaker_mapping(data: Any, context: str) -> Dict[str, str]:
    """Validate and normalize a speaker-id-to-name mapping object."""

    if not isinstance(data, dict):
        raise SystemExit(f"{context} must be a JSON object of speaker_id -> name.")

    mapping: Dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise SystemExit(f"{context} keys and values must be strings.")
        normalized_key = key.strip()
        normalized_value = value.strip()
        if not normalized_key:
            raise SystemExit(f"{context} keys cannot be empty.")
        if not normalized_value:
            raise SystemExit(f"{context} values cannot be empty.")
        mapping[normalized_key] = normalized_value

    return mapping


def _parse_speaker_windows(data: Any) -> List[SpeakerWindow]:
    """Validate and normalize time-window speaker maps."""

    if not isinstance(data, list):
        raise SystemExit("Speaker map 'windows' must be a list.")

    windows: List[SpeakerWindow] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise SystemExit(f"Speaker map window {index} must be an object.")
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise SystemExit(
                f"Speaker map window {index} requires numeric start and end."
            ) from exc
        if end <= start:
            raise SystemExit(f"Speaker map window {index} end must be greater than start.")
        mapping = _normalize_speaker_mapping(
            item.get("map"), f"Speaker map window {index} map"
        )
        windows.append(SpeakerWindow(start=start, end=end, mapping=mapping))

    return windows


def _load_speaker_map(path: Path) -> SpeakerMap:
    """Load speaker mapping JSON file."""

    try:
        data = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise SystemExit(f"Speaker map file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Speaker map file is not valid JSON: {exc}") from exc

    if isinstance(data, list):
        return SpeakerMap(
            raw=data,
            global_map={},
            chunk_maps={},
            windows=_parse_speaker_windows(data),
        )

    if not isinstance(data, dict):
        raise SystemExit("Speaker map must be a JSON object or a list of time windows.")

    if all(isinstance(value, str) for value in data.values()):
        return SpeakerMap(
            raw=data,
            global_map=_normalize_speaker_mapping(data, "Speaker map"),
            chunk_maps={},
            windows=[],
        )

    global_map = _normalize_speaker_mapping(data.get("global", {}), "Speaker map global")
    raw_chunks = data.get("chunks", {})
    if not isinstance(raw_chunks, dict):
        raise SystemExit("Speaker map 'chunks' must be an object of chunk_index -> map.")

    chunk_maps: Dict[int, Dict[str, str]] = {}
    for raw_index, raw_map in raw_chunks.items():
        try:
            chunk_index = int(raw_index)
        except (TypeError, ValueError) as exc:
            raise SystemExit("Speaker map chunk keys must be integer indexes.") from exc
        if chunk_index < 0:
            raise SystemExit("Speaker map chunk indexes must be non-negative.")
        chunk_maps[chunk_index] = _normalize_speaker_mapping(
            raw_map, f"Speaker map chunk {chunk_index}"
        )

    windows = _parse_speaker_windows(data.get("windows", []))
    return SpeakerMap(raw=data, global_map=global_map, chunk_maps=chunk_maps, windows=windows)


def _run_subprocess(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command and return the completed process."""

    try:
        result = subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError as exc:  # e.g., ffmpeg not found
        raise SystemExit(
            f"Required command not found: {cmd[0]!r}. Please install ffmpeg."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"Command failed ({cmd[0]}): {exc.stderr.strip() or exc.stdout.strip()}"
        ) from exc

    return result


def _probe_duration(path: Path) -> float:
    """Use ffprobe to determine media duration in seconds."""

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = _run_subprocess(cmd)
    output = result.stdout.strip()
    try:
        duration = float(output)
    except ValueError as exc:
        raise SystemExit(
            f"Unable to parse duration from ffprobe output: {output!r}"
        ) from exc

    if duration <= 0:
        raise SystemExit("ffprobe returned non-positive duration.")

    return duration


def _file_size_mb(path: Path) -> float:
    """Return file size in mebibytes for user-facing logs."""

    return path.stat().st_size / 1024 / 1024


def _stable_json_hash(data: Dict[str, Any]) -> str:
    """Return a stable sha256 hash for JSON-serializable data."""

    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_fingerprint(path: Path) -> Dict[str, Any]:
    """Return source file details used for cache scoping/invalidation."""

    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _source_cache_hash(path: Path) -> str:
    """Return the deterministic cache namespace for a source file."""

    return _stable_json_hash(_source_fingerprint(path))


def _has_video_stream(path: Path) -> bool:
    """Return whether ffprobe finds at least one video stream."""

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(path),
    ]
    result = _run_subprocess(cmd)
    return bool(result.stdout.strip())


def _should_preprocess_audio(
    path: Path, preprocess_audio: str, max_chunk_mb: int
) -> bool:
    """Determine whether to extract compressed mono audio before chunking."""

    if preprocess_audio == "never":
        return False

    if preprocess_audio == "always":
        return True

    limit_bytes = max_chunk_mb * 1024 * 1024
    return path.stat().st_size > limit_bytes or _has_video_stream(path)


def _preprocess_audio(path: Path, temp_dir: Path, verbose: bool = False) -> Path:
    """Extract upload-friendly mono Opus audio into the temporary directory."""

    out_file = temp_dir / f"{path.stem}{AUDIO_PREPROCESS_SUFFIX}"
    _log(
        verbose,
        f"[butts] Preprocessing audio for {path.name} -> {out_file.name} "
        f"(mono Opus {AUDIO_PREPROCESS_BITRATE}).",
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-c:a",
        "libopus",
        "-b:a",
        AUDIO_PREPROCESS_BITRATE,
        str(out_file),
    ]
    _run_subprocess(cmd)
    return out_file


def _chunk_reasons(
    path: Path,
    duration: float,
    chunking: str,
    max_chunk_mb: int,
    max_chunk_seconds: float,
) -> List[str]:
    """Return user-facing reasons a file needs chunking."""

    if chunking == "none":
        return []

    reasons: List[str] = []
    size_bytes = path.stat().st_size
    limit_bytes = max_chunk_mb * 1024 * 1024
    if size_bytes > limit_bytes:
        reasons.append(
            f"size {_file_size_mb(path):.2f} MiB exceeds {max_chunk_mb} MiB"
        )

    if duration > max_chunk_seconds:
        reasons.append(
            f"duration {duration:.2f}s exceeds {max_chunk_seconds:.2f}s"
        )

    return reasons


def _should_chunk(
    path: Path,
    duration: float,
    chunking: str,
    max_chunk_mb: int,
    max_chunk_seconds: float,
) -> bool:
    """Determine whether the file should be chunked."""

    return bool(
        _chunk_reasons(path, duration, chunking, max_chunk_mb, max_chunk_seconds)
    )


def _chunk_file(
    path: Path,
    duration: float,
    chunking: str,
    max_chunk_mb: int,
    max_chunk_seconds: float,
    verbose: bool = False,
    temp_dir: Path | None = None,
    source: Path | None = None,
) -> ChunkPlan:
    """Create chunks for the file if needed, returning chunk metadata."""

    size_bytes = path.stat().st_size
    limit_bytes = max_chunk_mb * 1024 * 1024
    reasons = _chunk_reasons(
        path, duration, chunking, max_chunk_mb, max_chunk_seconds
    )

    if not reasons:
        return ChunkPlan(
            source=source or path,
            chunks=[ChunkInfo(path=path, start=0.0, end=duration)],
            temp_dir=temp_dir,
        )

    bytes_per_second = size_bytes / duration
    if bytes_per_second <= 0:
        raise SystemExit("Unable to determine bytes per second for chunking.")

    overlap_budget = CHUNK_OVERLAP_SECONDS * 2
    size_limited_duration = limit_bytes / bytes_per_second
    chunk_duration = min(
        size_limited_duration - overlap_budget,
        max_chunk_seconds - overlap_budget,
    )
    if chunk_duration < MIN_CHUNK_CORE_SECONDS:
        raise SystemExit(
            "Unable to create chunks within both upload size and duration limits. "
            "Increase --max-chunk-mb or --max-chunk-seconds, or preprocess to a "
            "lower-bitrate audio file."
        )

    _log(
        verbose,
        f"[butts] Chunking {path.name} because {'; '.join(reasons)}. "
        f"Target core chunk duration: {chunk_duration:.2f}s "
        f"(max actual chunk duration: {max_chunk_seconds:.2f}s, "
        f"max chunk size: {max_chunk_mb} MiB).",
    )

    if temp_dir is None:
        temp_dir = Path(tempfile.mkdtemp(prefix="butts_chunks_"))
    chunks: List[ChunkInfo] = []
    start = 0.0
    index = 0

    while start < duration:
        end = min(start + chunk_duration, duration)
        chunk_start = 0.0 if index == 0 else max(0.0, start - CHUNK_OVERLAP_SECONDS)
        chunk_end = (
            duration if end >= duration else min(duration, end + CHUNK_OVERLAP_SECONDS)
        )
        out_file = temp_dir / f"{path.stem}_chunk{index:03d}{path.suffix}"
        planned_duration = chunk_end - chunk_start
        estimated_size_mb = (bytes_per_second * planned_duration) / 1024 / 1024

        _log(
            verbose,
            f"[butts] Creating chunk {index}: {chunk_start:.2f}s–{chunk_end:.2f}s "
            f"({planned_duration:.2f}s, estimated {estimated_size_mb:.2f} MiB) -> "
            f"{out_file.name}",
        )

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{chunk_start:.3f}",
            "-i",
            str(path),
            "-t",
            f"{chunk_end - chunk_start:.3f}",
            "-c",
            "copy",
            str(out_file),
        ]
        _run_subprocess(cmd)

        chunk_size_bytes = out_file.stat().st_size
        if chunk_size_bytes > limit_bytes:
            raise SystemExit(
                f"Created chunk {out_file.name} is {_file_size_mb(out_file):.2f} MiB, "
                f"which exceeds --max-chunk-mb={max_chunk_mb}. Increase "
                "--max-chunk-mb or preprocess to a lower-bitrate audio file."
            )

        if planned_duration > max_chunk_seconds + 0.001:
            raise SystemExit(
                f"Created chunk {out_file.name} is {planned_duration:.2f}s, "
                f"which exceeds --max-chunk-seconds={max_chunk_seconds:.2f}."
            )

        _log(
            verbose,
            f"[butts] Chunk {index} ready: {_file_size_mb(out_file):.2f} MiB, "
            f"{planned_duration:.2f}s.",
        )

        chunks.append(ChunkInfo(path=out_file, start=chunk_start, end=chunk_end))
        index += 1
        start = end

    return ChunkPlan(source=source or path, chunks=chunks, temp_dir=temp_dir)


def _prepare_chunks(
    path: Path,
    chunking: str,
    max_chunk_mb: int,
    max_chunk_seconds: float,
    preprocess_audio: str,
    verbose: bool,
) -> ChunkPlan:
    """Probe duration and create chunk plan."""

    temp_dir: Path | None = None
    input_path = path

    try:
        if _should_preprocess_audio(path, preprocess_audio, max_chunk_mb):
            temp_dir = Path(tempfile.mkdtemp(prefix="butts_audio_"))
            input_path = _preprocess_audio(path, temp_dir, verbose)
            preprocessed_duration = _probe_duration(input_path)
            _log(
                verbose,
                f"[butts] Preprocessed audio is {_file_size_mb(input_path):.2f} MiB, "
                f"{preprocessed_duration:.2f}s.",
            )
            duration = preprocessed_duration
        else:
            duration = _probe_duration(input_path)

        return _chunk_file(
            input_path,
            duration,
            chunking,
            max_chunk_mb,
            max_chunk_seconds,
            verbose,
            temp_dir=temp_dir,
            source=path,
        )
    except Exception:
        if temp_dir and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def _openai_endpoint() -> str:
    """Return the OpenAI transcription endpoint, honoring overrides."""

    base = os.environ.get("OPENAI_API_BASE")
    if base:
        return base.rstrip("/") + "/audio/transcriptions"
    return os.environ.get(
        "OPENAI_AUDIO_TRANSCRIPTIONS_URL",
        "https://api.openai.com/v1/audio/transcriptions",
    )


def _parse_segments(payload: Dict[str, Any]) -> List[Segment]:
    """Normalize segments from OpenAI response."""

    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list):
        raise SystemExit("OpenAI API response missing 'segments'.")

    segments: List[Segment] = []
    for index, segment in enumerate(raw_segments):
        try:
            speaker = str(segment["speaker"])
            start = float(segment["start"])
            end = float(segment["end"])
            text = str(segment.get("text", "")).strip()
            raw_speaker_value = segment.get("raw_speaker")
            chunk_index_value = segment.get("chunk_index")
        except (KeyError, TypeError, ValueError) as exc:
            raise SystemExit(
                f"Malformed segment at index {index}: {segment!r}"
            ) from exc

        raw_speaker = str(raw_speaker_value) if raw_speaker_value is not None else None
        try:
            chunk_index = (
                int(chunk_index_value) if chunk_index_value is not None else None
            )
        except (TypeError, ValueError) as exc:
            raise SystemExit(
                f"Malformed chunk_index at segment index {index}: {segment!r}"
            ) from exc

        segments.append(
            Segment(
                speaker=speaker,
                start=start,
                end=end,
                text=text,
                raw_speaker=raw_speaker,
                chunk_index=chunk_index,
            )
        )

    return segments


def _segment_to_dict(segment: Segment) -> Dict[str, Any]:
    """Serialize a normalized segment for JSON output/cache storage."""

    data: Dict[str, Any] = {
        "speaker": segment.speaker,
        "start": segment.start,
        "end": segment.end,
        "text": segment.text,
    }
    if segment.raw_speaker is not None:
        data["raw_speaker"] = segment.raw_speaker
    if segment.chunk_index is not None:
        data["chunk_index"] = segment.chunk_index
    return data


def _cache_options(
    *,
    chunking: str,
    max_chunk_mb: int,
    max_chunk_seconds: float,
    preprocess_audio: str,
) -> Dict[str, Any]:
    """Return transcription/chunking options that invalidate cached chunks."""

    return {
        "model": DEFAULT_TRANSCRIPTION_MODEL,
        "response_format": DEFAULT_RESPONSE_FORMAT,
        "openai_chunking_strategy": DEFAULT_OPENAI_CHUNKING_STRATEGY,
        "chunking": chunking,
        "max_chunk_mb": max_chunk_mb,
        "max_chunk_seconds": max_chunk_seconds,
        "preprocess_audio": preprocess_audio,
        "audio_preprocess_bitrate": AUDIO_PREPROCESS_BITRATE,
        "chunk_overlap_seconds": CHUNK_OVERLAP_SECONDS,
    }


def _chunk_cache_dir(out_dir: Path, source_file: Path) -> Path:
    """Return the cache directory for a source file."""

    return out_dir / CACHE_DIR_NAME / _source_cache_hash(source_file)


def _chunk_cache_path(out_dir: Path, source_file: Path, chunk_index: int) -> Path:
    """Return the cache path for a single chunk index."""

    return _chunk_cache_dir(out_dir, source_file) / f"chunk-{chunk_index:03d}.json"


def _chunk_cache_metadata(
    source_file: Path,
    chunk: ChunkInfo,
    *,
    chunk_index: int,
    total_chunks: int,
    options: Dict[str, Any],
) -> Dict[str, Any]:
    """Build metadata used to validate a cached chunk transcript."""

    return {
        "cache_version": CACHE_VERSION,
        "source": _source_fingerprint(source_file),
        "source_hash": _source_cache_hash(source_file),
        "chunk": {
            "index": chunk_index,
            "total_chunks": total_chunks,
            "start": chunk.start,
            "end": chunk.end,
            "duration": chunk.end - chunk.start,
            "file_name": chunk.path.name,
            "size_bytes": chunk.path.stat().st_size,
        },
        "options": options,
    }


def _load_cached_chunk(
    cache_path: Path,
    metadata: Dict[str, Any],
    chunk: ChunkInfo,
    verbose: bool,
) -> ChunkTranscript | None:
    """Load a cached chunk transcript when metadata still matches."""

    if not cache_path.exists():
        _log(verbose, f"[butts] Cache miss for {chunk.path.name}: no cached chunk.")
        return None

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        _log(verbose, f"[butts] Cache miss for {chunk.path.name}: invalid cache JSON.")
        return None

    if not isinstance(payload, dict):
        _log(verbose, f"[butts] Cache miss for {chunk.path.name}: invalid cache shape.")
        return None

    if payload.get("metadata") != metadata:
        _log(verbose, f"[butts] Cache miss for {chunk.path.name}: metadata changed.")
        return None

    try:
        segments = _parse_segments({"segments": payload.get("segments")})
    except SystemExit as exc:
        _log(verbose, f"[butts] Cache miss for {chunk.path.name}: {exc}.")
        return None

    language_value = payload.get("language")
    language = str(language_value) if language_value else None
    _log(
        verbose,
        f"[butts] Cache hit for {chunk.path.name}: {len(segments)} segment(s).",
    )
    return ChunkTranscript(chunk=chunk, segments=segments, language=language, cached=True)


def _write_chunk_cache(
    cache_path: Path,
    metadata: Dict[str, Any],
    transcript: ChunkTranscript,
    verbose: bool,
) -> None:
    """Persist a normalized chunk transcript for resumable reruns."""

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "language": transcript.language,
        "segments": [_segment_to_dict(segment) for segment in transcript.segments],
    }
    temp_path = cache_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp_path.replace(cache_path)
    _log(verbose, f"[butts] Wrote chunk cache to {cache_path}.")


def _transcribe_chunk(
    chunk: ChunkInfo,
    api_key: str,
    *,
    model: str = DEFAULT_TRANSCRIPTION_MODEL,
    response_format: str = DEFAULT_RESPONSE_FORMAT,
    chunking_strategy: str = DEFAULT_OPENAI_CHUNKING_STRATEGY,
    max_attempts: int = 5,
    verbose: bool = False,
) -> ChunkTranscript:
    """Send a chunk to the OpenAI API and return normalized segments."""

    url = _openai_endpoint()
    headers = {"Authorization": f"Bearer {api_key}"}
    retry_status = {429, 500, 502, 503, 504}
    attempt = 0
    backoff = 2.0

    while attempt < max_attempts:
        attempt += 1
        with chunk.path.open("rb") as file_handle:
            files = {"file": (chunk.path.name, file_handle, "application/octet-stream")}
            data = {
                "model": model,
                "response_format": response_format,
                "chunking_strategy": chunking_strategy,
            }

            try:
                response: Response = requests.post(
                    url,
                    headers=headers,
                    data=data,
                    files=files,
                    timeout=600,
                )
            except RequestException as exc:
                if attempt >= max_attempts:
                    raise SystemExit(f"Failed to contact OpenAI API: {exc}") from exc
                _log(
                    verbose,
                    f"[butts] OpenAI request error for {chunk.path.name} ({exc}); "
                    f"retrying in {backoff:.1f}s…",
                )
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue

        if response.status_code in retry_status and attempt < max_attempts:
            _log(
                verbose,
                f"[butts] OpenAI API returned {response.status_code} for {chunk.path.name}; "
                f"retrying in {backoff:.1f}s…",
            )
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
            continue

        if not response.ok:
            detail = response.text.strip()
            raise SystemExit(
                f"OpenAI API error ({response.status_code}) for {chunk.path.name}: "
                f"{detail or 'no details provided'}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise SystemExit("OpenAI API returned invalid JSON.") from exc

        segments = _parse_segments(payload)
        language = payload.get("language")

        _log(
            verbose,
            f"[butts] Received {len(segments)} segment(s) for chunk {chunk.path.name}.",
        )

        return ChunkTranscript(chunk=chunk, segments=segments, language=language)

    raise SystemExit("OpenAI API request failed after maximum retries.")


def _transcribe_chunk_cached(
    chunk: ChunkInfo,
    api_key: str,
    *,
    source_file: Path,
    out_dir: Path,
    chunk_index: int,
    total_chunks: int,
    options: Dict[str, Any],
    overwrite: bool,
    verbose: bool,
) -> ChunkTranscript:
    """Transcribe a chunk, reusing or writing a normalized cache entry."""

    cache_path = _chunk_cache_path(out_dir, source_file, chunk_index)
    metadata = _chunk_cache_metadata(
        source_file,
        chunk,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        options=options,
    )

    if overwrite:
        _log(verbose, f"[butts] Cache bypass for {chunk.path.name}: --overwrite set.")
    else:
        cached = _load_cached_chunk(cache_path, metadata, chunk, verbose)
        if cached is not None:
            return cached

    transcript = _transcribe_chunk(
        chunk,
        api_key,
        model=str(options["model"]),
        response_format=str(options["response_format"]),
        chunking_strategy=str(options["openai_chunking_strategy"]),
        verbose=verbose,
    )
    _write_chunk_cache(cache_path, metadata, transcript, verbose)
    return transcript


def _normalize_text(text: str) -> str:
    """Lowercase text and strip punctuation/extra whitespace for comparisons."""

    normalized = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()
    return normalized


def _merge_chunk_segments(chunks: Sequence[ChunkTranscript]) -> List[Segment]:
    """Merge segments from chunk transcripts, adjusting for offsets and overlaps."""

    adjusted: List[Segment] = []
    for chunk_index, chunk_result in enumerate(sorted(chunks, key=lambda ct: ct.chunk.start)):
        offset = chunk_result.chunk.start
        for segment in chunk_result.segments:
            adjusted.append(
                Segment(
                    speaker=segment.speaker,
                    start=segment.start + offset,
                    end=segment.end + offset,
                    text=segment.text,
                    raw_speaker=segment.raw_speaker,
                    chunk_index=chunk_index,
                )
            )

    adjusted.sort(key=lambda seg: seg.start)

    merged: List[Segment] = []
    for segment in adjusted:
        if not merged:
            merged.append(segment)
            continue

        prev = merged[-1]
        texts_match = prev.speaker == segment.speaker and _normalize_text(
            prev.text
        ) == _normalize_text(segment.text)

        if segment.start <= prev.end + SEGMENT_OVERLAP_TOLERANCE and texts_match:
            prev.end = max(prev.end, segment.end)
            continue

        if segment.start < prev.end:
            segment = Segment(
                speaker=segment.speaker,
                start=max(prev.end, segment.start),
                end=segment.end,
                text=segment.text,
                raw_speaker=segment.raw_speaker,
                chunk_index=segment.chunk_index,
            )

        merged.append(segment)

    return merged


def _detect_language(chunks: Sequence[ChunkTranscript]) -> str | None:
    """Return the first non-empty language detected across chunk transcripts."""

    for chunk in chunks:
        if chunk.language:
            return chunk.language
    return None


def _speaker_map_entry_count(speaker_map: SpeakerMap) -> int:
    """Return a rough count of mapping entries for logs."""

    return (
        len(speaker_map.global_map)
        + sum(len(mapping) for mapping in speaker_map.chunk_maps.values())
        + sum(len(window.mapping) for window in speaker_map.windows)
    )


def _has_speaker_map_entries(speaker_map: SpeakerMap | None) -> bool:
    """Return whether a speaker map contains any mapping entries."""

    if speaker_map is None:
        return False
    return _speaker_map_entry_count(speaker_map) > 0


def _window_applies(window: SpeakerWindow, segment: Segment) -> bool:
    """Return whether a time-window map applies to a segment."""

    midpoint = (segment.start + segment.end) / 2
    return window.start <= midpoint < window.end


def _resolve_speaker_label(segment: Segment, speaker_map: SpeakerMap) -> str:
    """Resolve a segment speaker using global, chunk, and time-window maps."""

    raw_speaker = segment.raw_speaker or segment.speaker
    resolved = speaker_map.global_map.get(raw_speaker, segment.speaker)
    if segment.chunk_index is not None:
        chunk_map = speaker_map.chunk_maps.get(segment.chunk_index, {})
        resolved = chunk_map.get(raw_speaker, resolved)

    for window in speaker_map.windows:
        if _window_applies(window, segment):
            resolved = window.mapping.get(raw_speaker, resolved)

    return resolved


def _apply_speaker_map_to_segments(
    segments: Sequence[Segment], speaker_map: SpeakerMap
) -> List[Segment]:
    """Return new segments with speaker labels remapped via speaker map rules."""

    if not _has_speaker_map_entries(speaker_map):
        return list(segments)

    remapped: List[Segment] = []
    for segment in segments:
        raw_speaker = segment.raw_speaker or segment.speaker
        remapped.append(
            Segment(
                speaker=_resolve_speaker_label(segment, speaker_map),
                start=segment.start,
                end=segment.end,
                text=segment.text,
                raw_speaker=raw_speaker,
                chunk_index=segment.chunk_index,
            )
        )

    return remapped


def _ensure_output_dir(path: Path) -> None:
    """Ensure the output directory exists."""

    path.mkdir(parents=True, exist_ok=True)


def _build_output_paths(out_dir: Path, source_file: Path) -> Dict[str, Path]:
    """Return base output paths (json/txt)."""

    base_name = source_file.with_suffix("")
    stem = base_name.name
    return {
        "json": out_dir / f"{stem}.json",
        "txt": out_dir / f"{stem}.txt",
    }


def _check_overwrite(
    path: Path, overwrite: bool, skip_existing: bool, verbose: bool
) -> bool:
    """Return whether to proceed writing file (False if skipping)."""

    if not path.exists():
        return True

    if skip_existing:
        _log(verbose, f"[butts] Skipping existing output at {path}.")
        return False

    if not overwrite:
        raise SystemExit(
            f"Output file {path} exists. Use --overwrite or --skip-existing."
        )

    return True


def _write_json_output(
    path: Path,
    file_path: Path,
    segments: Sequence[Segment],
    language: str | None,
    speaker_map: Any,
    *,
    rate_per_minute: float,
    duration_seconds: float,
) -> None:
    """Write JSON transcript output."""

    payload = {
        "file": str(file_path),
        "model": DEFAULT_TRANSCRIPTION_MODEL,
        "language": language or "unknown",
        "duration_seconds": duration_seconds,
        "segments": [_segment_to_dict(segment) for segment in segments],
        "speaker_map": speaker_map or None,
        "pricing": {
            "rate_per_minute_usd": rate_per_minute,
            "estimated_cost_usd": round((duration_seconds / 60) * rate_per_minute, 3),
        },
    }

    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_txt_output(path: Path, segments: Sequence[Segment]) -> None:
    """Write plain-text transcript output."""

    lines = []
    for segment in segments:
        lines.append(
            f"[{segment.start:>8.2f} - {segment.end:>8.2f}] {segment.speaker}: {segment.text}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_transcript_json(path: Path) -> Dict[str, Any]:
    """Read an existing transcript JSON file."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Transcript file is not valid JSON: {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise SystemExit(f"Transcript JSON must be an object: {path}")
    if not isinstance(data.get("segments"), list):
        raise SystemExit(f"Transcript JSON missing segments list: {path}")
    return data


def _remap_existing_transcripts(
    inputs: Sequence[Path],
    out_dir: Path,
    output_format: str,
    speaker_map: SpeakerMap,
    *,
    overwrite: bool,
    skip_existing: bool,
    verbose: bool,
) -> None:
    """Remap existing transcript JSON files without calling OpenAI."""

    _ensure_output_dir(out_dir)
    formats = {"json"}
    if output_format == "txt":
        formats = {"txt"}
    elif output_format == "json+txt":
        formats = {"json", "txt"}

    for transcript_path in inputs:
        data = _read_transcript_json(transcript_path)
        segments = _parse_segments({"segments": data["segments"]})
        remapped_segments = _apply_speaker_map_to_segments(segments, speaker_map)
        duration_seconds = float(
            data.get(
                "duration_seconds",
                remapped_segments[-1].end if remapped_segments else 0.0,
            )
        )
        language_value = data.get("language")
        language = str(language_value) if language_value else None
        outputs = _build_output_paths(out_dir, transcript_path)

        if "json" in formats and _check_overwrite(
            outputs["json"], overwrite, skip_existing, verbose
        ):
            _write_json_output(
                outputs["json"],
                Path(str(data.get("file", transcript_path))),
                remapped_segments,
                language,
                speaker_map.raw,
                rate_per_minute=float(
                    data.get("pricing", {}).get("rate_per_minute_usd", 0.006)
                    if isinstance(data.get("pricing"), dict)
                    else 0.006
                ),
                duration_seconds=duration_seconds,
            )
            _log(verbose, f"[butts] Wrote remapped JSON transcript to {outputs['json']}")

        if "txt" in formats and _check_overwrite(
            outputs["txt"], overwrite, skip_existing, verbose
        ):
            _write_txt_output(outputs["txt"], remapped_segments)
            _log(verbose, f"[butts] Wrote remapped text transcript to {outputs['txt']}")


def _inspect_transcript_speakers(inputs: Sequence[Path]) -> None:
    """Print speaker label summaries for existing JSON transcripts."""

    for transcript_path in inputs:
        data = _read_transcript_json(transcript_path)
        segments = _parse_segments({"segments": data["segments"]})
        _emit(f"[butts] Speaker inspection for {transcript_path}")
        if not segments:
            _emit("  (no segments)")
            continue

        grouped: Dict[str, Dict[str, List[str]]] = {}
        for segment in segments:
            chunk_key = (
                str(segment.chunk_index)
                if segment.chunk_index is not None
                else "unassigned"
            )
            speaker_key = segment.raw_speaker or segment.speaker
            grouped.setdefault(chunk_key, {}).setdefault(speaker_key, []).append(
                segment.text
            )

        def chunk_sort_key(chunk_key: str) -> tuple[int, str]:
            if chunk_key == "unassigned":
                return (1, chunk_key)
            return (0, f"{int(chunk_key):09d}")

        for chunk_key in sorted(grouped, key=chunk_sort_key):
            label = (
                f"chunk {chunk_key}"
                if chunk_key != "unassigned"
                else "unassigned chunk"
            )
            _emit(f"  {label}:")
            speakers = grouped[chunk_key]
            for speaker in sorted(speakers):
                snippets = []
                for text in speakers[speaker][:3]:
                    snippet = _format_snippet(text)
                    if snippet:
                        snippets.append(f'"{snippet}"')
                snippet_text = " | ".join(snippets) if snippets else "(no text)"
                _emit(
                    f"    {speaker}: {len(speakers[speaker])} segment(s); "
                    f"examples: {snippet_text}"
                )


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the CLI."""

    started_at = time.perf_counter()
    args = parse_args(argv)
    _validate_flags(args)
    api_key = "" if args.remap_only or args.inspect_speakers else _ensure_openai_key()
    if args.remap_only or args.inspect_speakers:
        _validate_transcript_files(args.inputs)
    else:
        _validate_input_files(args.inputs)

    speaker_map: SpeakerMap | None = None
    if args.speaker_map:
        speaker_map = _load_speaker_map(args.speaker_map)
        count = _speaker_map_entry_count(speaker_map)
        suffix = "entry" if count == 1 else "entries"
        _log(args.verbose, f"[butts] Loaded speaker map with {count} {suffix}.")

    if args.inspect_speakers:
        _inspect_transcript_speakers(args.inputs)
        _log(
            args.verbose,
            f"[butts] Speaker inspection completed in "
            f"{_format_elapsed(time.perf_counter() - started_at)}.",
        )
        return 0

    if args.remap_only:
        if speaker_map is None:
            raise SystemExit("--remap-only requires --speaker-map <file>.")
        _remap_existing_transcripts(
            args.inputs,
            args.out,
            args.format,
            speaker_map,
            overwrite=args.overwrite,
            skip_existing=args.skip_existing,
            verbose=args.verbose,
        )
        _log(
            args.verbose,
            f"[butts] Remap completed in "
            f"{_format_elapsed(time.perf_counter() - started_at)}.",
        )
        return 0

    _ensure_output_dir(args.out)
    cache_options = _cache_options(
        chunking=args.chunking,
        max_chunk_mb=args.max_chunk_mb,
        max_chunk_seconds=args.max_chunk_seconds,
        preprocess_audio=args.preprocess_audio,
    )
    _log(
        args.verbose,
        f"[butts] Large-file strategy: {args.large_file_strategy} "
        f"(preprocess-audio={args.preprocess_audio}, chunking={args.chunking}, "
        f"max-chunk-mb={args.max_chunk_mb}, "
        f"max-chunk-seconds={args.max_chunk_seconds:g}).",
    )
    transcription_results: Dict[Path, List[ChunkTranscript]] = {}

    for file_path in args.inputs:
        file_started_at = time.perf_counter()
        plan = _prepare_chunks(
            file_path,
            args.chunking,
            args.max_chunk_mb,
            args.max_chunk_seconds,
            args.preprocess_audio,
            args.verbose,
        )
        try:
            mode = "chunked" if len(plan.chunks) > 1 else "single"
            _log(
                args.verbose,
                f"[butts] Prepared {len(plan.chunks)} {mode} segment(s) for {file_path.name}.",
            )

            chunk_results: List[ChunkTranscript] = []
            total_chunks = len(plan.chunks)
            for index, chunk in enumerate(plan.chunks, start=1):
                chunk_started_at = time.perf_counter()
                _log(
                    args.verbose,
                    f"[butts] Transcribing chunk {index}/{total_chunks} for {file_path.name}…",
                )
                chunk_result = _transcribe_chunk_cached(
                    chunk,
                    api_key,
                    source_file=file_path,
                    out_dir=args.out,
                    chunk_index=index - 1,
                    total_chunks=total_chunks,
                    options=cache_options,
                    overwrite=args.overwrite,
                    verbose=args.verbose,
                )
                chunk_results.append(chunk_result)
                source = "cache" if chunk_result.cached else "OpenAI"
                _log(
                    args.verbose,
                    f"[butts] Chunk {index}/{total_chunks} for {file_path.name} "
                    f"completed from {source} in "
                    f"{_format_elapsed(time.perf_counter() - chunk_started_at)} "
                    f"with {len(chunk_result.segments)} segment(s).",
                )

            transcription_results[file_path] = chunk_results
            _log(
                args.verbose,
                f"[butts] Finished transcription for {file_path.name} in "
                f"{_format_elapsed(time.perf_counter() - file_started_at)}.",
            )
        finally:
            plan.cleanup()

    merged_results: Dict[Path, Dict[str, Any]] = {}
    total_raw_segments = 0
    for file_path, chunks in transcription_results.items():
        total_raw_segments += sum(len(chunk.segments) for chunk in chunks)
        merged_segments = _merge_chunk_segments(chunks)
        if (
            args.apply_speaker_map
            and speaker_map is not None
            and _has_speaker_map_entries(speaker_map)
        ):
            merged_segments = _apply_speaker_map_to_segments(
                merged_segments, speaker_map
            )
        merged_results[file_path] = {
            "segments": merged_segments,
            "language": _detect_language(chunks),
            "speaker_map": speaker_map.raw if speaker_map else None,
        }
        _log(
            args.verbose,
            f"[butts] Merged {len(merged_segments)} segment(s) for {file_path.name}.",
        )

    rate_per_minute = 0.006  # gpt-4o-transcribe-diarize pricing
    total_duration_seconds = 0.0
    for file_path, data in merged_results.items():
        segments = data["segments"]
        language = data["language"]
        speaker_map_meta = data["speaker_map"] if data["speaker_map"] else None
        duration_seconds = segments[-1].end if segments else 0.0
        total_duration_seconds += duration_seconds

        outputs = _build_output_paths(args.out, file_path)
        formats = {
            "json",
        }
        if args.format == "txt":
            formats = {"txt"}
        elif args.format == "json+txt":
            formats = {"json", "txt"}

        if "json" in formats and _check_overwrite(
            outputs["json"], args.overwrite, args.skip_existing, args.verbose
        ):
            _write_json_output(
                outputs["json"],
                file_path,
                segments,
                language,
                speaker_map_meta,
                rate_per_minute=rate_per_minute,
                duration_seconds=duration_seconds,
            )
            _log(
                args.verbose,
                f"[butts] Wrote JSON transcript to {outputs['json']}",
            )

        if "txt" in formats and _check_overwrite(
            outputs["txt"], args.overwrite, args.skip_existing, args.verbose
        ):
            _write_txt_output(outputs["txt"], segments)
            _log(
                args.verbose,
                f"[butts] Wrote text transcript to {outputs['txt']}",
            )

    _log(
        args.verbose,
        f"[butts] Processed {total_raw_segments} raw segment(s).",
    )
    total_chunks = sum(len(chunks) for chunks in transcription_results.values())
    cache_hits = sum(
        1 for chunks in transcription_results.values() for chunk in chunks if chunk.cached
    )
    api_requests = total_chunks - cache_hits
    estimated_cost = round((total_duration_seconds / 60) * rate_per_minute, 3)
    _log(
        args.verbose,
        f"[butts] Summary: files={len(transcription_results)}, chunks={total_chunks}, "
        f"api_requests={api_requests}, cache_hits={cache_hits}, "
        f"transcript_duration={total_duration_seconds:.2f}s, "
        f"estimated_cost_usd={estimated_cost:.3f}, "
        f"elapsed={_format_elapsed(time.perf_counter() - started_at)}.",
    )

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
