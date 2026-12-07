"""AXI discovery, help, doctor, and result summary documents."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .models import (
    DEFAULT_MAX_CHUNK_MB,
    DEFAULT_MAX_CHUNK_SECONDS,
    DEFAULT_TRANSCRIPTION_MODEL,
    LOCAL_DEFAULT_MAX_CHUNK_MB,
    LOCAL_DEFAULT_MAX_CHUNK_SECONDS,
    LOCAL_DEFAULT_MODEL,
    PROG,
    BackendConfig,
)


def executable_path() -> str:
    """Return the current executable path with the home directory collapsed to ~."""

    path = os.path.abspath(sys.argv[0])
    home = os.path.expanduser("~").rstrip(os.sep)
    if home:
        if path == home:
            return "~"
        if path.startswith(home + os.sep):
            return "~" + path[len(home) :]
    return path


def _recent_transcripts(cwd: Path, limit: int = 5) -> tuple[int, list[dict[str, Any]]]:
    transcripts_dir = cwd / "transcripts"
    if not transcripts_dir.is_dir():
        return 0, []
    files = sorted(
        (p for p in transcripts_dir.glob("*.json") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    total = len(files)
    rows = [
        {
            "file": str(p.relative_to(cwd)),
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


def home_document(backend: BackendConfig, cwd: Path | None = None) -> dict[str, object]:
    """Content-first AXI home view for bare `butts` invocation."""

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

    total, recent = _recent_transcripts(root)
    if total == 0:
        doc["transcripts"] = "0 JSON transcripts found in ./transcripts"
    else:
        doc["transcripts_count"] = f"{len(recent)} of {total} total in ./transcripts"
        doc["transcripts"] = recent

    help_lines = [
        (
            f"{PROG} <file.webm> --out transcripts --format json+txt "
            "-- transcribe with default backend"
        ),
        (
            f"{PROG} <file.webm> --backend local --base-url http://localhost:8080/v1 "
            "--out transcripts -- transcribe with local STT"
        ),
        f"{PROG} <transcript.json> --inspect-speakers -- inspect speaker labels by chunk",
        f"{PROG} doctor -- check backend, credentials, and ffmpeg availability",
        f"{PROG} --help -- show all flags, defaults, and config options",
    ]
    doc["help"] = help_lines
    return doc


def help_document() -> dict[str, object]:
    """Concise AXI reference document for `butts --help`."""

    return {
        "usage": f"{PROG} [options] <inputs...> | {PROG} doctor",
        "description": (
            "Transcribe audio/video files into JSON and/or TXT using OpenAI "
            "diarization or a configurable local OpenAI-compatible STT endpoint."
        ),
        "modes": [
            f"{PROG} -- show live backend status and recent transcripts in ./transcripts",
            f"{PROG} <media...> [options] -- transcribe audio/video files",
            f"{PROG} <transcript.json...> --inspect-speakers -- summarize speaker labels by chunk",
            (
                f"{PROG} <transcript.json...> --remap-only --speaker-map <map.json> -- "
                "re-label speakers without an API call"
            ),
            f"{PROG} doctor -- verify local backend config, credentials, and ffmpeg",
        ],
        "flags": [
            "-o, --out DIR: output directory (default: transcripts)",
            "--format {json,txt,json+txt}: output format (default: json)",
            "--backend {openai,local}: backend preset (default: openai)",
            (
                "--base-url URL: OpenAI-compatible API base URL "
                "(required with --backend local; e.g. http://localhost:8080/v1)"
            ),
            (
                f"--model MODEL: transcription model (openai: {DEFAULT_TRANSCRIPTION_MODEL}; "
                f"local: {LOCAL_DEFAULT_MODEL})"
            ),
            "--api-key KEY: optional API key override (never printed to stdout)",
            "--diarize / --no-diarize: request diarized_json vs verbose_json",
            "--config PATH: JSON config file (default: ~/.config/butts/config.json)",
            "--chunking {auto,none}: automatic chunking (default: auto)",
            (
                f"--max-chunk-mb N: max chunk size in MiB (openai: {DEFAULT_MAX_CHUNK_MB}; "
                f"local: {LOCAL_DEFAULT_MAX_CHUNK_MB})"
            ),
            (
                "--max-chunk-seconds SEC: max chunk duration "
                f"(openai: {DEFAULT_MAX_CHUNK_SECONDS:g}; "
                f"local: {LOCAL_DEFAULT_MAX_CHUNK_SECONDS:g})"
            ),
            "--preprocess-audio {auto,always,never}: mono Opus audio extraction (default: auto)",
            "--large-file-strategy {quality,fast,legacy}: chunking preset (default: quality)",
            "--speaker-map FILE: JSON speaker map (flat, global/chunks/windows)",
            "--apply-speaker-map: apply --speaker-map during transcription",
            "--remap-only: remap existing JSON transcripts without transcribing",
            "--inspect-speakers: summarize speaker labels in existing JSON transcripts",
            "--overwrite / --skip-existing: control existing output files",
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
            (
                f"{PROG} memo.mp4 --backend local --base-url http://localhost:8080/v1 "
                "--out transcripts"
            ),
            (
                f"{PROG} memo.mp4 --base-url http://localhost:8080/v1 "
                f"--model {LOCAL_DEFAULT_MODEL} --no-diarize"
            ),
            f"{PROG} transcripts/meeting.json --inspect-speakers",
        ],
    }


def doctor_help_document() -> dict[str, object]:
    """AXI help document for `butts doctor --help`."""

    return {
        "command": "doctor -- report backend config, credential status, and ffmpeg availability",
        "usage": (
            f"{PROG} doctor [--backend openai|local] [--base-url URL] "
            "[--model MODEL] [--config PATH]"
        ),
        "description": (
            "Inspect effective backend settings, API key presence, config path, and "
            "ffmpeg/ffprobe availability without making any network requests."
        ),
        "examples": [
            f"{PROG} doctor",
            f"{PROG} doctor --backend local --base-url http://localhost:8080/v1",
        ],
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
    first_json = next(
        (out for item in files for out in item.get("written", []) if out.endswith(".json")),
        None,
    )
    if first_json and backend.diarize:
        doc["help"] = [
            f"{PROG} {first_json} --inspect-speakers",
            f"{PROG} {first_json} --remap-only --speaker-map <map.json> --overwrite",
        ]
    return doc


def remap_summary_document(results: Sequence[dict[str, Any]]) -> dict[str, object]:
    """Concise TOON summary emitted on stdout after --remap-only."""

    return {
        "status": "ok",
        "mode": "remap",
        "files": list(results),
    }


def inspect_speakers_document(inspections: Sequence[dict[str, Any]]) -> dict[str, object]:
    """Structured TOON output for --inspect-speakers."""

    doc: dict[str, object] = {
        "mode": "inspect-speakers",
        "files": list(inspections),
    }
    if inspections:
        first_file = inspections[0]["file"]
        if any(item.get("segments", 0) > 0 for item in inspections):
            doc["help"] = [
                (
                    f"{PROG} {first_file} --remap-only --speaker-map <map.json> "
                    "--format json+txt --overwrite"
                )
            ]
    return doc
