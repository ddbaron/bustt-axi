"""Speaker map loading, 3-layer label resolution, and speaker inspection."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .backend import parse_segments
from .models import PROG, Segment, SpeakerMap, SpeakerWindow, failure
from .output import redact


def _normalize_speaker_mapping(data: Any, context: str) -> dict[str, str]:
    if not isinstance(data, dict):
        raise failure(
            f"{context} must be a JSON object of speaker_id -> name.",
            'Use a JSON object such as {"A": "Alice", "B": "Bob"}.',
        )

    mapping: dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise failure(
                f"{context} keys and values must be strings.",
                "Ensure every speaker ID and display name in the map is a string.",
            )
        normalized_key = key.strip()
        normalized_value = value.strip()
        if not normalized_key:
            raise failure(
                f"{context} keys cannot be empty.",
                "Provide non-empty speaker IDs in your speaker map.",
            )
        if not normalized_value:
            raise failure(
                f"{context} values cannot be empty.",
                "Provide non-empty speaker names in your speaker map.",
            )
        mapping[normalized_key] = normalized_value

    return mapping


def _parse_speaker_windows(data: Any) -> list[SpeakerWindow]:
    if not isinstance(data, list):
        raise failure(
            "Speaker map 'windows' must be a list.",
            'Use [{"start": 0, "end": 60, "map": {"A": "Alice"}}].',
        )

    windows: list[SpeakerWindow] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise failure(
                f"Speaker map window {index} must be an object.",
                'Each window needs {"start": <sec>, "end": <sec>, "map": {...}}.',
            )
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise failure(
                f"Speaker map window {index} requires numeric start and end.",
                'Each window needs {"start": <sec>, "end": <sec>, "map": {...}}.',
            ) from exc
        if end <= start:
            raise failure(
                f"Speaker map window {index} end must be greater than start.",
                "Ensure window end > start in seconds.",
            )
        mapping = _normalize_speaker_mapping(item.get("map"), f"Speaker map window {index} map")
        windows.append(SpeakerWindow(start=start, end=end, mapping=mapping))

    return windows


def load_speaker_map(path: Path) -> SpeakerMap:
    """Load and validate a speaker mapping JSON file."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise failure(
            f"Speaker map file not found: {path}",
            f"Check the path passed to --speaker-map and rerun `{PROG}`.",
        ) from exc
    except json.JSONDecodeError as exc:
        raise failure(
            f"Speaker map file is not valid JSON: {exc}",
            f"Fix the JSON syntax in {path} and rerun.",
        ) from exc

    if isinstance(data, list):
        return SpeakerMap(
            raw=data,
            global_map={},
            chunk_maps={},
            windows=_parse_speaker_windows(data),
        )

    if not isinstance(data, dict):
        raise failure(
            "Speaker map must be a JSON object or a list of time windows.",
            'Use {"A": "Alice"} or {"global": {...}, "chunks": {...}, "windows": [...]}.',
        )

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
        raise failure(
            "Speaker map 'chunks' must be an object of chunk_index -> map.",
            'Use {"chunks": {"0": {"A": "Alice"}}}.',
        )

    chunk_maps: dict[int, dict[str, str]] = {}
    for raw_index, raw_map in raw_chunks.items():
        try:
            chunk_index = int(raw_index)
        except (TypeError, ValueError) as exc:
            raise failure(
                "Speaker map chunk keys must be integer indexes.",
                'Use integer string keys such as "0", "1" under "chunks".',
            ) from exc
        if chunk_index < 0:
            raise failure(
                "Speaker map chunk indexes must be non-negative.",
                "Use chunk indexes >= 0.",
            )
        chunk_maps[chunk_index] = _normalize_speaker_mapping(
            raw_map, f"Speaker map chunk {chunk_index}"
        )

    windows = _parse_speaker_windows(data.get("windows", []))
    return SpeakerMap(raw=data, global_map=global_map, chunk_maps=chunk_maps, windows=windows)


def speaker_map_entry_count(speaker_map: SpeakerMap) -> int:
    """Return the total number of mapping entries across all layers."""

    return (
        len(speaker_map.global_map)
        + sum(len(mapping) for mapping in speaker_map.chunk_maps.values())
        + sum(len(window.mapping) for window in speaker_map.windows)
    )


def has_speaker_map_entries(speaker_map: SpeakerMap | None) -> bool:
    """Return whether a speaker map contains any mapping entries."""

    return speaker_map is not None and speaker_map_entry_count(speaker_map) > 0


def _window_applies(window: SpeakerWindow, segment: Segment) -> bool:
    midpoint = (segment.start + segment.end) / 2
    return window.start <= midpoint < window.end


def resolve_speaker_label(segment: Segment, speaker_map: SpeakerMap) -> str:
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


def apply_speaker_map_to_segments(
    segments: Sequence[Segment], speaker_map: SpeakerMap
) -> list[Segment]:
    """Return new segments with speaker labels remapped via speaker map rules."""

    if not has_speaker_map_entries(speaker_map):
        return list(segments)

    remapped: list[Segment] = []
    for segment in segments:
        raw_speaker = segment.raw_speaker or segment.speaker
        remapped.append(
            Segment(
                speaker=resolve_speaker_label(segment, speaker_map),
                start=segment.start,
                end=segment.end,
                text=segment.text,
                raw_speaker=raw_speaker,
                chunk_index=segment.chunk_index,
            )
        )
    return remapped


def read_transcript_json(path: Path) -> dict[str, Any]:
    """Read and validate an existing transcript JSON file."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise failure(
            f"Transcript file is not valid JSON: {path}: {exc}",
            "Pass a valid bustt-axi transcript JSON file.",
        ) from exc

    if not isinstance(data, dict):
        raise failure(
            f"Transcript JSON must be an object: {path}",
            "Pass a valid bustt-axi transcript JSON file.",
        )
    if not isinstance(data.get("segments"), list):
        raise failure(
            f"Transcript JSON missing segments list: {path}",
            "Pass a valid bustt-axi transcript JSON file.",
        )
    return data


def inspect_transcript_speakers(
    inputs: Sequence[Path], *, full: bool = False, secrets: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    """Summarize speaker labels by chunk for existing JSON transcripts."""

    inspections: list[dict[str, Any]] = []
    for transcript_path in inputs:
        data = read_transcript_json(transcript_path)
        segments = parse_segments({"segments": data["segments"]})
        if not segments:
            inspections.append({"file": str(transcript_path), "segments": 0, "chunks": []})
            continue

        grouped: dict[str, dict[str, list[str]]] = {}
        for segment, raw_segment in zip(segments, data["segments"], strict=True):
            chunk_key = (
                str(segment.chunk_index) if segment.chunk_index is not None else "unassigned"
            )
            speaker_key = segment.raw_speaker or segment.speaker
            text = raw_segment.get("text") or ""
            grouped.setdefault(chunk_key, {}).setdefault(speaker_key, []).append(text)

        def chunk_sort_key(chunk_key: str) -> tuple[int, str]:
            if chunk_key == "unassigned":
                return (1, chunk_key)
            return (0, f"{int(chunk_key):09d}")

        chunk_summaries: list[dict[str, Any]] = []
        for chunk_key in sorted(grouped, key=chunk_sort_key):
            speakers = grouped[chunk_key]
            speaker_rows: list[dict[str, Any]] = []
            for speaker in sorted(speakers):
                texts = [text for text in speakers[speaker] if text.strip()]
                examples = "\n".join(texts)
                safe_examples = str(redact(examples, secrets))
                row = {
                    "speaker": speaker,
                    "segments": len(speakers[speaker]),
                    "examples": safe_examples if full else " ".join(safe_examples.split()),
                }
                if not full and len(row["examples"]) > 500:
                    row["examples"] = row["examples"][:500].rstrip() + "…"
                    row["original_chars"] = len(examples)
                row["examples"] = row["examples"] or "(no text)"
                speaker_rows.append(row)
            chunk_summaries.append({"chunk": chunk_key, "speakers": speaker_rows})

        inspections.append(
            {
                "file": str(transcript_path),
                "segments": len(segments),
                "chunks": chunk_summaries,
            }
        )
    return inspections
