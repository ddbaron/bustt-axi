"""Transcription backend abstraction and OpenAI-compatible HTTP client."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol

import requests
from requests import Response
from requests.exceptions import RequestException

from .cache import chunk_cache_metadata, chunk_cache_path, load_cached_chunk, write_chunk_cache
from .models import (
    UNLABELLED_SPEAKER,
    BackendConfig,
    ChunkInfo,
    ChunkTranscript,
    Segment,
    failure,
    parse_non_negative_number,
)
from .output import log_verbose

RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


class TranscriptionBackend(Protocol):
    """Pluggable transcription backend boundary.

    Any OpenAI-compatible endpoint (OpenAI cloud, local non-diarized STT, or a
    future local diarized_json endpoint) implements this interface without CLI
    changes.
    """

    config: BackendConfig

    def transcribe(self, chunk: ChunkInfo, *, verbose: bool = False) -> ChunkTranscript:
        """Transcribe one audio chunk into normalized segments."""


def parse_segments(
    payload: dict[str, Any],
    *,
    default_speaker: str | None = None,
) -> list[Segment]:
    """Normalize segments from a diarized_json or verbose_json response."""

    raw_text = payload.get("text")
    if raw_text is not None and not isinstance(raw_text, str):
        raise failure(
            "Malformed transcription response text: expected a string or null.",
            "Verify the endpoint response matches diarized_json or verbose_json.",
        )

    raw_segments = payload.get("segments")
    if isinstance(raw_segments, list) and raw_segments:
        segments: list[Segment] = []
        for index, segment in enumerate(raw_segments):
            if not isinstance(segment, dict):
                raise failure(
                    f"Malformed segment at index {index}: expected object.",
                    "Check that the transcription endpoint returns valid JSON segments.",
                )
            try:
                raw_speaker_field = segment.get("speaker")
                if raw_speaker_field is None:
                    if default_speaker is None:
                        raise KeyError("speaker")
                    speaker = default_speaker
                else:
                    speaker = str(raw_speaker_field)
                text_value = segment.get("text")
                raw_speaker_value = segment.get("raw_speaker")
                chunk_index_value = segment.get("chunk_index")
            except (KeyError, TypeError, ValueError) as exc:
                raise failure(
                    f"Malformed segment at index {index} in transcription response.",
                    "Verify the endpoint response matches diarized_json or verbose_json.",
                ) from exc

            if text_value is not None and not isinstance(text_value, str):
                raise failure(
                    f"Malformed text at segment index {index}: expected string or null.",
                    "Verify the endpoint response matches diarized_json or verbose_json.",
                )
            text = (text_value or "").strip()

            start = parse_non_negative_number(
                segment.get("start"),
                f"Segment start at index {index}",
                hint="Verify the endpoint response has numeric segment timings.",
            )
            end = parse_non_negative_number(
                segment.get("end"),
                f"Segment end at index {index}",
                hint="Verify the endpoint response has numeric segment timings.",
            )
            if end < start:
                raise failure(
                    f"Segment end at index {index} is before its start.",
                    "Verify the endpoint response has ordered segment timings.",
                )

            raw_speaker = str(raw_speaker_value) if raw_speaker_value is not None else None
            if chunk_index_value is None:
                chunk_index = None
            else:
                chunk_index_number = parse_non_negative_number(
                    chunk_index_value,
                    f"chunk_index at segment index {index}",
                    hint="Verify the transcript JSON has non-negative integer chunk_index values.",
                )
                if not chunk_index_number.is_integer():
                    raise failure(
                        f"chunk_index at segment index {index} must be an integer.",
                        "Verify the transcript JSON has non-negative integer chunk_index values.",
                    )
                chunk_index = int(chunk_index_number)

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

    if default_speaker is not None:
        if not isinstance(raw_segments, list) and "text" not in payload:
            raise failure(
                "Transcription API response missing 'segments' or 'text'.",
                "Verify the configured model and endpoint support the requested response_format.",
            )
        fallback_text = (raw_text or "").strip()
        if not fallback_text:
            return []
        duration = parse_non_negative_number(
            payload.get("duration"),
            "transcription response duration",
            default=0.0,
            hint="Verify the endpoint returns a numeric duration or segments.",
        )
        return [
            Segment(
                speaker=default_speaker,
                start=0.0,
                end=duration,
                text=fallback_text,
            )
        ]

    if isinstance(raw_segments, list):
        return []

    raise failure(
        "Transcription API response missing 'segments'.",
        "Verify the configured model and endpoint support the requested response_format.",
    )


class OpenAICompatibleBackend:
    """HTTP client for OpenAI and OpenAI-compatible /v1/audio/transcriptions endpoints."""

    def __init__(
        self,
        config: BackendConfig,
        *,
        max_attempts: int = 5,
        timeout_seconds: int = 600,
    ) -> None:
        self.config = config
        self.max_attempts = max_attempts
        self.timeout_seconds = timeout_seconds

    def _build_request_data(self) -> dict[str, str]:
        data: dict[str, str] = {
            "model": self.config.model,
            "response_format": self.config.response_format,
        }
        if self.config.chunking_strategy is not None:
            data["chunking_strategy"] = self.config.chunking_strategy
        return data

    def _build_headers(self) -> dict[str, str]:
        if self.config.api_key:
            return {"Authorization": f"Bearer {self.config.api_key}"}
        return {}

    def transcribe(self, chunk: ChunkInfo, *, verbose: bool = False) -> ChunkTranscript:
        """Send a chunk to the configured transcription endpoint."""

        url = self.config.transcriptions_url
        headers = self._build_headers()
        data = self._build_request_data()
        default_speaker = None if self.config.diarize else UNLABELLED_SPEAKER

        attempt = 0
        backoff = 2.0

        while attempt < self.max_attempts:
            attempt += 1
            with chunk.path.open("rb") as file_handle:
                files = {"file": (chunk.path.name, file_handle, "application/octet-stream")}
                try:
                    response: Response = requests.post(
                        url,
                        headers=headers,
                        data=data,
                        files=files,
                        timeout=self.timeout_seconds,
                    )
                except RequestException as exc:
                    if attempt >= self.max_attempts:
                        raise failure(
                            f"Failed to contact transcription endpoint ({url}): {exc}",
                            "Check network/tailnet reachability and --base-url, then retry.",
                        ) from exc
                    log_verbose(
                        verbose,
                        f"[bustt-axi] Request error for {chunk.path.name} ({exc}); "
                        f"retrying in {backoff:.1f}s…",
                    )
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
                    continue

            if response.status_code in RETRY_STATUS_CODES and attempt < self.max_attempts:
                log_verbose(
                    verbose,
                    f"[bustt-axi] Endpoint returned {response.status_code} for {chunk.path.name}; "
                    f"retrying in {backoff:.1f}s…",
                )
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                continue

            if not response.ok:
                detail = response.text.strip()
                help_line = "Verify --base-url, --model, and credentials, then retry."
                if (
                    response.status_code == 400
                    and self.config.diarize
                    and "diarized_json" in detail
                ):
                    help_line = (
                        "This endpoint does not support diarized_json. "
                        "Rerun with `--no-diarize` or `--backend local`."
                    )
                raise failure(
                    f"Transcription API error ({response.status_code}) for {chunk.path.name}: "
                    f"{detail or 'no details provided'}",
                    help_line,
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise failure(
                    "Transcription API returned invalid JSON.",
                    "Verify --base-url points to an OpenAI-compatible transcriptions endpoint.",
                ) from exc

            if not isinstance(payload, dict):
                raise failure(
                    "Transcription API returned a non-object JSON payload.",
                    "Verify the endpoint returns an OpenAI-compatible JSON object.",
                )

            segments = parse_segments(payload, default_speaker=default_speaker)
            language_val = payload.get("language")
            language = str(language_val) if language_val else None

            log_verbose(
                verbose,
                f"[bustt-axi] Received {len(segments)} segment(s) for chunk {chunk.path.name}.",
            )
            return ChunkTranscript(chunk=chunk, segments=segments, language=language)

        raise failure(
            "Transcription API request failed after maximum retries.",
            "Check endpoint health and rerun; completed chunks are cached.",
        )


def create_backend(config: BackendConfig) -> TranscriptionBackend:
    """Create the transcription backend for the resolved configuration."""

    return OpenAICompatibleBackend(config)


def transcribe_chunk_cached(
    backend: TranscriptionBackend,
    chunk: ChunkInfo,
    *,
    source_file: Path,
    out_dir: Path,
    chunk_index: int,
    total_chunks: int,
    options: dict[str, Any],
    overwrite: bool,
    verbose: bool,
) -> ChunkTranscript:
    """Transcribe a chunk, reusing or writing a normalized cache entry."""

    cache_path = chunk_cache_path(out_dir, source_file, chunk_index)
    metadata = chunk_cache_metadata(
        source_file,
        chunk,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        options=options,
    )

    if overwrite:
        log_verbose(verbose, f"[bustt-axi] Cache bypass for {chunk.path.name}: --overwrite set.")
    else:
        cached = load_cached_chunk(cache_path, metadata, chunk, verbose)
        if cached is not None:
            return cached

    transcript = backend.transcribe(chunk, verbose=verbose)
    write_chunk_cache(cache_path, metadata, transcript, verbose)
    return transcript
