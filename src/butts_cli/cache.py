"""Resumable per-chunk transcript cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .models import (
    AUDIO_PREPROCESS_BITRATE,
    CACHE_DIR_NAME,
    CACHE_VERSION,
    CHUNK_OVERLAP_SECONDS,
    BackendConfig,
    ChunkInfo,
    ChunkTranscript,
    CliError,
    Segment,
    parse_non_negative_number,
)
from .output import log_verbose


def segment_to_dict(segment: Segment) -> dict[str, Any]:
    """Serialize a normalized segment for JSON output or cache storage."""

    data: dict[str, Any] = {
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


def stable_json_hash(data: dict[str, Any]) -> str:
    """Return a stable sha256 hash for JSON-serializable data."""

    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def source_fingerprint(path: Path) -> dict[str, Any]:
    """Return source file details used for cache scoping/invalidation."""

    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def source_cache_hash(path: Path) -> str:
    """Return the deterministic cache namespace for a source file."""

    return stable_json_hash(source_fingerprint(path))


def cache_options(
    *,
    backend: BackendConfig,
    chunking: str,
    max_chunk_mb: int,
    max_chunk_seconds: float,
    preprocess_audio: str,
) -> dict[str, Any]:
    """Return transcription/chunking options that invalidate cached chunks."""

    return {
        "backend": backend.name,
        "base_url": backend.base_url,
        "model": backend.model,
        "diarize": backend.diarize,
        "response_format": backend.response_format,
        "openai_chunking_strategy": backend.chunking_strategy,
        "chunking": chunking,
        "max_chunk_mb": max_chunk_mb,
        "max_chunk_seconds": max_chunk_seconds,
        "preprocess_audio": preprocess_audio,
        "audio_preprocess_bitrate": AUDIO_PREPROCESS_BITRATE,
        "chunk_overlap_seconds": CHUNK_OVERLAP_SECONDS,
    }


def chunk_cache_dir(out_dir: Path, source_file: Path) -> Path:
    """Return the cache directory for a source file."""

    return out_dir / CACHE_DIR_NAME / source_cache_hash(source_file)


def chunk_cache_path(out_dir: Path, source_file: Path, chunk_index: int) -> Path:
    """Return the cache path for a single chunk index."""

    return chunk_cache_dir(out_dir, source_file) / f"chunk-{chunk_index:03d}.json"


def chunk_cache_metadata(
    source_file: Path,
    chunk: ChunkInfo,
    *,
    chunk_index: int,
    total_chunks: int,
    options: dict[str, Any],
) -> dict[str, Any]:
    """Build metadata used to validate a cached chunk transcript."""

    return {
        "cache_version": CACHE_VERSION,
        "source": source_fingerprint(source_file),
        "source_hash": source_cache_hash(source_file),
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


def _parse_cached_segments(raw_segments: Any) -> list[Segment] | None:
    if not isinstance(raw_segments, list):
        return None
    segments: list[Segment] = []
    for item in raw_segments:
        if not isinstance(item, dict):
            return None
        try:
            speaker = str(item["speaker"])
            start = parse_non_negative_number(
                item.get("start"),
                "cached segment start",
                hint="Discard the cache and re-transcribe to refresh segment timings.",
            )
            end = parse_non_negative_number(
                item.get("end"),
                "cached segment end",
                hint="Discard the cache and re-transcribe to refresh segment timings.",
            )
            if end < start:
                return None
            text = str(item.get("text") or "").strip()
            raw_speaker_val = item.get("raw_speaker")
            chunk_index_val = item.get("chunk_index")
            raw_speaker = str(raw_speaker_val) if raw_speaker_val is not None else None
            if chunk_index_val is None:
                chunk_index = None
            else:
                chunk_index_number = parse_non_negative_number(
                    chunk_index_val,
                    "cached chunk_index",
                    hint="Discard the cache and re-transcribe to refresh chunk indices.",
                )
                if not chunk_index_number.is_integer():
                    return None
                chunk_index = int(chunk_index_number)
        except (CliError, KeyError, TypeError, ValueError):
            return None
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


def load_cached_chunk(
    cache_path: Path,
    metadata: dict[str, Any],
    chunk: ChunkInfo,
    verbose: bool,
) -> ChunkTranscript | None:
    """Load a cached chunk transcript when metadata still matches."""

    if not cache_path.exists():
        log_verbose(verbose, f"[bustt-axi] Cache miss for {chunk.path.name}: no cached chunk.")
        return None

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        log_verbose(verbose, f"[bustt-axi] Cache miss for {chunk.path.name}: invalid cache JSON.")
        return None

    if not isinstance(payload, dict):
        log_verbose(verbose, f"[bustt-axi] Cache miss for {chunk.path.name}: invalid cache shape.")
        return None

    if payload.get("metadata") != metadata:
        log_verbose(verbose, f"[bustt-axi] Cache miss for {chunk.path.name}: metadata changed.")
        return None

    segments = _parse_cached_segments(payload.get("segments"))

    if segments is None:
        log_verbose(verbose, f"[bustt-axi] Cache miss for {chunk.path.name}: malformed segments.")
        return None

    language_value = payload.get("language")
    language = str(language_value) if language_value else None
    log_verbose(
        verbose,
        f"[bustt-axi] Cache hit for {chunk.path.name}: {len(segments)} segment(s).",
    )
    return ChunkTranscript(chunk=chunk, segments=segments, language=language, cached=True)


def write_chunk_cache(
    cache_path: Path,
    metadata: dict[str, Any],
    transcript: ChunkTranscript,
    verbose: bool,
) -> None:
    """Persist a normalized chunk transcript for resumable reruns."""

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "language": transcript.language,
        "segments": [segment_to_dict(segment) for segment in transcript.segments],
    }
    temp_path = cache_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp_path.replace(cache_path)
    log_verbose(verbose, f"[bustt-axi] Wrote chunk cache to {cache_path}.")
