"""Transcript merging, JSON/TXT output writers, and remap workflow."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .backend import parse_segments
from .cache import segment_to_dict
from .models import (
    DEFAULT_TRANSCRIPTION_MODEL,
    OPENAI_RATE_PER_MINUTE_USD,
    SEGMENT_OVERLAP_TOLERANCE,
    ChunkTranscript,
    Segment,
    SpeakerMap,
    failure,
    parse_non_negative_number,
)
from .output import log_verbose
from .speakers import apply_speaker_map_to_segments, read_transcript_json


def normalize_text(text: str) -> str:
    """Lowercase text and strip punctuation/extra whitespace for comparisons."""

    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def merge_chunk_segments(chunks: Sequence[ChunkTranscript]) -> list[Segment]:
    """Merge segments from chunk transcripts, adjusting for offsets and overlaps."""

    adjusted: list[Segment] = []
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

    merged: list[Segment] = []
    for segment in adjusted:
        if not merged:
            merged.append(segment)
            continue

        prev = merged[-1]
        prev_text = normalize_text(prev.text)
        segment_text = normalize_text(segment.text)
        texts_match = prev.speaker == segment.speaker and prev_text == segment_text

        if segment.start <= prev.end + SEGMENT_OVERLAP_TOLERANCE and texts_match:
            prev.end = max(prev.end, segment.end)
            continue

        if segment.start < prev.end:
            if segment.end <= prev.end:
                if prev.speaker == segment.speaker and segment_text in prev_text:
                    continue
            else:
                segment = Segment(
                    speaker=segment.speaker,
                    start=prev.end,
                    end=segment.end,
                    text=segment.text,
                    raw_speaker=segment.raw_speaker,
                    chunk_index=segment.chunk_index,
                )

        merged.append(segment)

    merged.sort(key=lambda seg: seg.start)
    return merged


def detect_language(chunks: Sequence[ChunkTranscript]) -> str | None:
    """Return the first non-empty language detected across chunk transcripts."""

    for chunk in chunks:
        if chunk.language:
            return chunk.language
    return None


def ensure_output_dir(path: Path) -> None:
    """Ensure the output directory exists."""

    path.mkdir(parents=True, exist_ok=True)


def build_output_paths(out_dir: Path, source_file: Path) -> dict[str, Path]:
    """Return base output paths (json/txt)."""

    stem = source_file.with_suffix("").name
    return {
        "json": out_dir / f"{stem}.json",
        "txt": out_dir / f"{stem}.txt",
    }


def check_overwrite(path: Path, overwrite: bool, skip_existing: bool, verbose: bool) -> bool:
    """Return whether to proceed writing file (False if skipping)."""

    if not path.exists():
        return True
    if not path.is_file():
        raise failure(
            f"Output path {path} is not a file.",
            "Choose an --out directory without conflicting entries.",
        )

    if skip_existing:
        log_verbose(verbose, f"[bustt-axi] Skipping existing output at {path}.")
        return False

    if not overwrite:
        raise failure(
            f"Output file {path} already exists.",
            "Rerun with `--overwrite` to replace it or `--skip-existing` to keep it.",
        )

    return True


def plan_output_writes(
    inputs: Sequence[Path],
    out_dir: Path,
    formats: Sequence[str],
    *,
    overwrite: bool,
    skip_existing: bool,
    verbose: bool,
) -> dict[Path, list[str]]:
    """Assign each input its output paths and return the skipped ones per input."""

    skipped_by_input: dict[Path, list[str]] = {}
    owners: dict[Path, Path] = {}
    for file_path in dict.fromkeys(inputs):
        skipped = []
        for kind in formats:
            path = build_output_paths(out_dir, file_path)[kind]
            owner = owners.setdefault(path, file_path)
            if owner != file_path:
                raise failure(
                    f"Inputs {owner} and {file_path} share output {path}.",
                    "Run the inputs separately with distinct --out directories.",
                )
            if not check_overwrite(path, overwrite, skip_existing, verbose):
                skipped.append(str(path))
        skipped_by_input[file_path] = skipped
    return skipped_by_input


def write_json_output(
    path: Path,
    file_path: Path,
    segments: Sequence[Segment],
    language: str | None,
    speaker_map: Any,
    *,
    model: str = DEFAULT_TRANSCRIPTION_MODEL,
    rate_per_minute: float,
    duration_seconds: float,
    diarized: bool = True,
) -> None:
    """Write JSON transcript output."""

    payload = {
        "file": str(file_path),
        "model": model,
        "diarized": diarized,
        "language": language or "unknown",
        "duration_seconds": duration_seconds,
        "segments": [segment_to_dict(segment) for segment in segments],
        "speaker_map": speaker_map or None,
        "pricing": {
            "rate_per_minute_usd": rate_per_minute,
            "estimated_cost_usd": round((duration_seconds / 60) * rate_per_minute, 3),
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_txt_output(path: Path, segments: Sequence[Segment]) -> None:
    """Write plain-text transcript output."""

    lines = [
        f"[{segment.start:>8.2f} - {segment.end:>8.2f}] {segment.speaker}: {segment.text}"
        for segment in segments
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def remap_existing_transcripts(
    inputs: Sequence[Path],
    out_dir: Path,
    output_format: str,
    speaker_map: SpeakerMap,
    *,
    overwrite: bool,
    skip_existing: bool,
    verbose: bool,
) -> list[dict[str, Any]]:
    """Remap existing transcript JSON files without calling any transcription API."""

    ensure_output_dir(out_dir)
    formats = output_format.split("+")
    skipped_outputs = plan_output_writes(
        inputs,
        out_dir,
        formats,
        overwrite=overwrite,
        skip_existing=skip_existing,
        verbose=verbose,
    )
    results: list[dict[str, Any]] = []
    for transcript_path in inputs:
        outputs = build_output_paths(out_dir, transcript_path)
        skipped = list(skipped_outputs[transcript_path])
        if len(skipped) == len(formats):
            results.append(
                {
                    "input": str(transcript_path),
                    "written": [],
                    "skipped": skipped,
                    "segments": None,
                    "speakers": None,
                }
            )
            continue
        data = read_transcript_json(transcript_path)
        segments = parse_segments({"segments": data["segments"]})
        remapped_segments = apply_speaker_map_to_segments(segments, speaker_map)
        duration_seconds = parse_non_negative_number(
            data.get("duration_seconds"),
            "duration_seconds",
            default=max((segment.end for segment in remapped_segments), default=0.0),
            hint=f"Fix duration_seconds in {transcript_path} or re-transcribe the file.",
        )
        language_value = data.get("language")
        language = str(language_value) if language_value else None
        model = str(data.get("model", DEFAULT_TRANSCRIPTION_MODEL))
        diarized = bool(data.get("diarized", True))
        pricing = data.get("pricing")
        rate_per_minute = parse_non_negative_number(
            pricing.get("rate_per_minute_usd") if isinstance(pricing, dict) else None,
            "pricing.rate_per_minute_usd",
            default=OPENAI_RATE_PER_MINUTE_USD,
            hint=(
                f"Fix pricing.rate_per_minute_usd in {transcript_path} or re-transcribe the file."
            ),
        )

        written: list[str] = []

        if "json" in formats and str(outputs["json"]) not in skipped:
            if check_overwrite(outputs["json"], overwrite, skip_existing, verbose):
                write_json_output(
                    outputs["json"],
                    Path(str(data.get("file", transcript_path))),
                    remapped_segments,
                    language,
                    speaker_map.raw,
                    model=model,
                    rate_per_minute=rate_per_minute,
                    duration_seconds=duration_seconds,
                    diarized=diarized,
                )
                written.append(str(outputs["json"]))
                log_verbose(
                    verbose, f"[bustt-axi] Wrote remapped JSON transcript to {outputs['json']}"
                )
            else:
                skipped.append(str(outputs["json"]))

        if "txt" in formats and str(outputs["txt"]) not in skipped:
            if check_overwrite(outputs["txt"], overwrite, skip_existing, verbose):
                write_txt_output(outputs["txt"], remapped_segments)
                written.append(str(outputs["txt"]))
                log_verbose(
                    verbose, f"[bustt-axi] Wrote remapped text transcript to {outputs['txt']}"
                )
            else:
                skipped.append(str(outputs["txt"]))

        speakers = sorted({seg.speaker for seg in remapped_segments})
        results.append(
            {
                "input": str(transcript_path),
                "written": written,
                "skipped": skipped,
                "segments": len(remapped_segments),
                "speakers": len(speakers),
            }
        )
    return results
