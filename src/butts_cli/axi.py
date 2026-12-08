"""AXI discovery, help, doctor, and result summary documents."""

from __future__ import annotations

import os
import shlex
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .models import (
    DEFAULT_MAX_CHUNK_MB,
    DEFAULT_MAX_CHUNK_SECONDS,
    DEFAULT_TRANSCRIPTION_MODEL,
    LOCAL_DEFAULT_BASE_URL,
    LOCAL_DEFAULT_MAX_CHUNK_MB,
    LOCAL_DEFAULT_MAX_CHUNK_SECONDS,
    LOCAL_DEFAULT_MODEL,
    PROG,
    BackendConfig,
)
from .sessionlog import session_history_fields

HOME_HELP = [
    f"{PROG} <file.webm> --out transcripts --format json+txt",
    f"{PROG} <transcript.json> --inspect-speakers",
    f"{PROG} doctor",
]
DEFAULT_SUMMARY_FIELDS = ("input", "written", "skipped", "segments")
REMAP_FIELDS = ("speakers",)
TRANSCRIBE_FIELDS = (*REMAP_FIELDS, "duration_seconds", "chunks")


def executable_path() -> str:
    """Return a runnable command for this CLI with the home directory collapsed to ~."""

    path = os.path.abspath(sys.argv[0])
    if not (os.path.isfile(path) and os.access(path, os.X_OK)):
        return f"{shlex.quote(sys.executable)} -m butts_cli.cli"
    home = os.path.expanduser("~").rstrip(os.sep)
    if home:
        if path == home:
            return "~"
        if path.startswith(home + os.sep):
            return "~" + path[len(home) :]
    return path


def _recent_transcripts(cwd: Path, limit: int | None = 5) -> tuple[int, list[dict[str, Any]]]:
    transcripts_dir = cwd / "transcripts"
    if not transcripts_dir.is_dir():
        return 0, []
    files = sorted(
        (p for p in transcripts_dir.iterdir() if p.suffix in {".json", ".txt"} and p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    total = len(files)
    rows = [
        {
            "file": str(p.relative_to(cwd)),
            "format": p.suffix[1:],
            "size_kb": round(p.stat().st_size / 1024, 1),
        }
        for p in files[:limit]
    ]
    return total, rows


def _credential_summary(backend: BackendConfig) -> str:
    if not backend.require_api_key:
        if backend.api_key:
            return "API key explicitly configured for this non-OpenAI endpoint."
        return "No API key required for this non-OpenAI endpoint (OPENAI_API_KEY is not sent)."
    if backend.api_key:
        return "API key available for the OpenAI endpoint."
    return "API key missing; export OPENAI_API_KEY=..., pass --api-key, or use --backend local."


def home_document(
    backend: BackendConfig, cwd: Path | None = None, *, full: bool = False
) -> dict[str, object]:
    """Content-first AXI home view for bare `bustt-axi` invocation."""

    root = Path.cwd() if cwd is None else cwd
    mode = "diarized" if backend.diarize else "unlabelled"
    doc: dict[str, object] = {
        "bin": executable_path(),
        "description": (
            "Transcribe audio/video files with OpenAI diarization or a local "
            "OpenAI-compatible STT backend."
        ),
        "backend": (
            f"{backend.name} ({backend.base_url}, model={backend.model}, "
            f"mode={mode}, limits={backend.max_chunk_mb}MiB/{backend.max_chunk_seconds:g}s)"
        ),
        "credential": _credential_summary(backend),
    }

    total, recent = _recent_transcripts(root, None if full else 5)
    if total == 0:
        doc["transcripts"] = "0 JSON or TXT transcripts found in ./transcripts"
    else:
        doc["transcripts_count"] = f"{len(recent)} of {total} total in ./transcripts"
        doc["transcripts"] = recent

    doc.update(session_history_fields(root))

    if len(recent) < total:
        doc["help"] = [*HOME_HELP, f"{PROG} --full -- show all {total} transcript files"]
    else:
        doc["help"] = HOME_HELP
    return doc


def help_document() -> dict[str, object]:
    """Concise AXI reference document for `bustt-axi --help`."""

    return {
        "usage": (
            f"{PROG} [options] <inputs...> | {PROG} doctor | {PROG} setup hooks | {PROG} context"
        ),
        "description": (
            "Transcribe audio/video files into JSON and/or TXT using OpenAI "
            "diarization or a configurable local OpenAI-compatible STT endpoint."
        ),
        "modes": [
            f"{PROG} -- show backend status, recent transcripts, and session summaries",
            f"{PROG} <media...> [options] -- transcribe audio/video files",
            f"{PROG} <transcript.json...> --inspect-speakers -- summarize speaker labels by chunk",
            (
                f"{PROG} <transcript.json...> --remap-only --speaker-map <map.json> -- "
                "re-label speakers without an API call"
            ),
            f"{PROG} setup hooks -- manage opt-in workspace session integrations",
            f"{PROG} context -- show recent workspace session activity",
            f"{PROG} doctor -- verify local backend config, credentials, and ffmpeg",
        ],
        "flags": [
            "-o, --out DIR: output directory (default: transcripts)",
            "--format {json,txt,json+txt}: output format (default: json)",
            "--backend {openai,local}: backend preset (default: openai)",
            (
                "--base-url URL: OpenAI-compatible API base URL "
                f"(local default: {LOCAL_DEFAULT_BASE_URL})"
            ),
            (
                f"--model MODEL: transcription model (openai: {DEFAULT_TRANSCRIPTION_MODEL}; "
                f"local: {LOCAL_DEFAULT_MODEL})"
            ),
            "--api-key KEY (alias --api-k): optional API key override",
            "--diarize / --no-diarize: request diarized_json vs verbose_json",
            "--config PATH (alias --conf): JSON config file "
            "(default: ~/.config/bustt-axi/config.json; fallback: ~/.config/butts/config.json)",
            "--chunking {auto,none} (alias --chunk): automatic chunking (default: auto)",
            (
                f"--max-chunk-mb N: max chunk size in MiB (openai: {DEFAULT_MAX_CHUNK_MB}; "
                f"local: {LOCAL_DEFAULT_MAX_CHUNK_MB})"
            ),
            (
                "--max-chunk-seconds SEC (alias --max-chunk-sec): max chunk duration "
                f"(openai: {DEFAULT_MAX_CHUNK_SECONDS:g}; "
                f"local: {LOCAL_DEFAULT_MAX_CHUNK_SECONDS:g})"
            ),
            "--preprocess-audio {auto,always,never} (alias --preprocess): "
            "mono Opus audio extraction (default: auto)",
            "--large-file-strategy {quality,fast,legacy}: chunking preset (default: quality)",
            "--speaker-map FILE: JSON speaker map (flat, global/chunks/windows)",
            "--apply-speaker-map: apply --speaker-map during transcription",
            "--remap-only: remap existing JSON transcripts without transcribing",
            "--inspect-speakers: summarize speaker labels in existing JSON transcripts",
            "--overwrite / --skip-existing: control existing output files",
            "--fields LIST: add comma-separated summary fields "
            "(speakers, duration_seconds, chunks; remap supports speakers)",
            "--full: show every home transcript or all speaker example text",
            "--verbose: emit progress diagnostics to stderr",
            "-v, -V, --version: print version and exit",
            "-h, --help: show this help",
        ],
        "environment": [
            "OPENAI_API_KEY: key for OpenAI endpoints only (never sent to non-OpenAI URLs)",
            "BUTTS_API_KEY: explicit key for the configured endpoint (OpenAI or local)",
            "BUTTS_BACKEND: default backend preset (openai or local)",
            "BUTTS_BASE_URL / OPENAI_API_BASE: API base URL override",
            "BUTTS_MODEL: model override",
            "BUTTS_DIARIZE: true/false override for diarized_json vs verbose_json",
            "BUTTS_CONFIG: path to JSON config file",
        ],
        "examples": [
            f"{PROG} meeting.webm --out transcripts --format json+txt",
            f"{PROG} memo.mp4 --backend local --out transcripts",
            (
                f"{PROG} memo.mp4 --base-url {LOCAL_DEFAULT_BASE_URL} "
                f"--model {LOCAL_DEFAULT_MODEL} --no-diarize"
            ),
            f"{PROG} transcripts/meeting.json --inspect-speakers",
        ],
    }


def context_help_document() -> dict[str, object]:
    """Reference for the local session history commands."""

    return {
        "usage": f"{PROG} context [end]",
        "description": "Show recent activity summaries for this workspace.",
        "output": (
            "Shows recent_sessions: 0 when there is no activity, or "
            "recent_sessions_warning when history cannot be read."
        ),
        "operations": [
            "end: read hook JSON from stdin and record local command counts silently",
        ],
        "examples": [f"{PROG} context", f"{PROG} context end"],
        "help": [f"{PROG} setup hooks --help", PROG],
    }


def doctor_help_document() -> dict[str, object]:
    """AXI help document for the local diagnostics command."""

    backend_flags = (
        "--backend ",
        "--base-url ",
        "--model ",
        "--api-key ",
        "--diarize ",
        "--config ",
        "--max-chunk-",
        "--large-file-strategy ",
        "-h, ",
    )
    return {
        "usage": f"{PROG} doctor [backend flags]",
        "description": "Check backend configuration, credentials, and media tooling offline.",
        "flags": [flag for flag in help_document()["flags"] if flag.startswith(backend_flags)],
        "examples": [f"{PROG} doctor", f"{PROG} doctor --backend local"],
    }


def doctor_document(backend: BackendConfig) -> dict[str, object]:
    """Local diagnostic report without making network requests."""

    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    return {
        "backend": backend.name,
        "base_url": backend.base_url,
        "transcriptions_url": backend.transcriptions_url,
        "model": backend.model,
        "diarize": backend.diarize,
        "response_format": backend.response_format,
        "max_chunk_mb": backend.max_chunk_mb,
        "max_chunk_seconds": backend.max_chunk_seconds,
        "rate_per_minute_usd": backend.rate_per_minute_usd,
        "credential": _credential_summary(backend),
        "config_file": backend.config_path or "none",
        "ffmpeg": ffmpeg_path or "missing (install ffmpeg)",
        "ffprobe": ffprobe_path or "missing (install ffmpeg)",
        "help": [
            f"{PROG} <file.webm> --backend local --format json+txt",
            f"{PROG} <file.webm> --format json+txt",
        ],
    }


def transcribe_summary_document(
    *,
    backend: BackendConfig,
    files: Sequence[dict[str, Any]],
    total_chunks: int,
    cache_hits: int,
    total_duration_seconds: float,
    estimated_cost_usd: float,
) -> dict[str, object]:
    """Concise TOON summary emitted on stdout after transcription."""

    doc: dict[str, object] = {
        "status": "ok",
        "backend": backend.name,
        "model": backend.model,
        "diarized": backend.diarize,
        "files": list(files),
        "chunks": total_chunks,
        "api_requests": total_chunks - cache_hits,
        "cache_hits": cache_hits,
        "duration_seconds": round(total_duration_seconds, 2),
        "estimated_cost_usd": estimated_cost_usd,
    }
    return doc


def summarize_outputs(
    doc: dict[str, object], files: Sequence[dict[str, Any]], fields: Sequence[str]
) -> dict[str, object]:
    """Project output rows and include totals before dropping unrequested fields."""

    doc["files"] = [
        {field: item[field] for field in (*DEFAULT_SUMMARY_FIELDS, *fields)} for item in files
    ]
    doc["file_count"] = len(files)
    doc["written_count"] = sum(len(item["written"]) for item in files)
    doc["skipped_count"] = sum(len(item["skipped"]) for item in files)
    doc["segment_count"] = sum(item["segments"] or 0 for item in files)
    paths = (path for item in files for path in (*item["written"], *item["skipped"]))
    first_json = next((path for path in paths if path.endswith(".json")), None)
    if first_json:
        doc["help"] = [f"{PROG} --inspect-speakers -- {shlex.quote(first_json)}"]
    else:
        doc["help"] = HOME_HELP
    return doc


def inspect_speakers_document(
    inspections: Sequence[dict[str, Any]], *, full: bool
) -> dict[str, object]:
    """Report totals, explicit empty transcripts, and relevant next commands."""

    doc: dict[str, object] = {
        "mode": "inspect-speakers",
        "file_count": len(inspections),
        "segment_count": sum(item["segments"] for item in inspections),
        "chunk_count": sum(len(item["chunks"]) for item in inspections),
        "speaker_group_count": sum(
            len(chunk["speakers"]) for item in inspections for chunk in item["chunks"]
        ),
        "files": [
            item if item["segments"] else {**item, "chunks": "0 speaker segments found"}
            for item in inspections
        ],
    }
    help_lines = []
    for item in inspections:
        if item["segments"]:
            path = shlex.quote(item["file"])
            help_lines.append(
                f"{PROG} --remap-only --speaker-map <map.json> "
                f"--out transcripts/remapped --format json+txt -- {path}"
            )
            break
    if not full and any(
        row.get("original_chars") is not None
        for item in inspections
        for chunk in item["chunks"]
        for row in chunk["speakers"]
    ):
        paths = shlex.join([item["file"] for item in inspections])
        help_lines.append(f"{PROG} --inspect-speakers --full -- {paths}")
    doc["help"] = help_lines or HOME_HELP
    return doc
