"""Command-line interface for the butts transcription tool."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
import re
import json
from typing import Any, Dict, List, Sequence

import requests
from requests import Response
from requests.exceptions import RequestException

ALLOWED_EXTENSIONS = {".webm", ".mp4", ".mp3", ".m4a", ".wav"}
CHUNK_OVERLAP_SECONDS = 1.5
SEGMENT_OVERLAP_TOLERANCE = 0.3


def _log(verbose: bool, message: str) -> None:
    """Print a message when verbose logging is enabled."""

    if verbose:
        print(message)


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


@dataclass
class ChunkTranscript:
    """Transcription result for a chunk."""

    chunk: ChunkInfo
    segments: List[Segment]
    language: str | None = None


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
        nargs="+",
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = build_parser()
    return parser.parse_args(argv)


def _validate_flags(args: argparse.Namespace) -> None:
    """Validate mutually exclusive flags and value ranges."""

    if args.overwrite and args.skip_existing:
        raise SystemExit("Cannot use --overwrite and --skip-existing together.")

    if args.max_chunk_mb <= 0:
        raise SystemExit("--max-chunk-mb must be a positive integer.")

    if args.apply_speaker_map and not args.speaker_map:
        raise SystemExit("--apply-speaker-map requires --speaker-map <file>.")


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


def _load_speaker_map(path: Path) -> Dict[str, str]:
    """Load speaker mapping JSON file."""

    try:
        data = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise SystemExit(f"Speaker map file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Speaker map file is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise SystemExit("Speaker map must be a JSON object of speaker_id -> name.")

    mapping: Dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise SystemExit("Speaker map keys and values must be strings.")
        normalized_value = value.strip()
        if not normalized_value:
            raise SystemExit("Speaker map values cannot be empty.")
        mapping[key.strip()] = normalized_value

    return mapping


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


def _should_chunk(path: Path, chunking: str, max_chunk_mb: int) -> bool:
    """Determine whether the file should be chunked."""

    if chunking == "none":
        return False

    size_bytes = path.stat().st_size
    limit_bytes = max_chunk_mb * 1024 * 1024
    return size_bytes > limit_bytes


def _chunk_file(
    path: Path,
    duration: float,
    chunking: str,
    max_chunk_mb: int,
    verbose: bool = False,
) -> ChunkPlan:
    """Create chunks for the file if needed, returning chunk metadata."""

    size_bytes = path.stat().st_size
    limit_bytes = max_chunk_mb * 1024 * 1024

    if not _should_chunk(path, chunking, max_chunk_mb):
        return ChunkPlan(
            source=path,
            chunks=[ChunkInfo(path=path, start=0.0, end=duration)],
            temp_dir=None,
        )

    bytes_per_second = size_bytes / duration
    if bytes_per_second <= 0:
        raise SystemExit("Unable to determine bytes per second for chunking.")

    approx_chunk_duration = limit_bytes / bytes_per_second
    chunk_duration = max(10.0, approx_chunk_duration)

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

        _log(
            verbose,
            f"[butts] Creating chunk {index}: {chunk_start:.2f}s–{chunk_end:.2f}s -> {out_file.name}",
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

        chunks.append(ChunkInfo(path=out_file, start=chunk_start, end=chunk_end))
        index += 1
        start = end

    return ChunkPlan(source=path, chunks=chunks, temp_dir=temp_dir)


def _prepare_chunks(
    path: Path, chunking: str, max_chunk_mb: int, verbose: bool
) -> ChunkPlan:
    """Probe duration and create chunk plan."""

    duration = _probe_duration(path)
    return _chunk_file(path, duration, chunking, max_chunk_mb, verbose)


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
        except (KeyError, TypeError, ValueError) as exc:
            raise SystemExit(
                f"Malformed segment at index {index}: {segment!r}"
            ) from exc

        segments.append(Segment(speaker=speaker, start=start, end=end, text=text))

    return segments


def _transcribe_chunk(
    chunk: ChunkInfo,
    api_key: str,
    *,
    model: str = "gpt-4o-transcribe-diarize",
    response_format: str = "diarized_json",
    chunking_strategy: str = "auto",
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


def _normalize_text(text: str) -> str:
    """Lowercase text and strip punctuation/extra whitespace for comparisons."""

    normalized = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()
    return normalized


def _merge_chunk_segments(chunks: Sequence[ChunkTranscript]) -> List[Segment]:
    """Merge segments from chunk transcripts, adjusting for offsets and overlaps."""

    adjusted: List[Segment] = []
    for chunk_result in sorted(chunks, key=lambda ct: ct.chunk.start):
        offset = chunk_result.chunk.start
        for segment in chunk_result.segments:
            adjusted.append(
                Segment(
                    speaker=segment.speaker,
                    start=segment.start + offset,
                    end=segment.end + offset,
                    text=segment.text,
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
            )

        merged.append(segment)

    return merged


def _detect_language(chunks: Sequence[ChunkTranscript]) -> str | None:
    """Return the first non-empty language detected across chunk transcripts."""

    for chunk in chunks:
        if chunk.language:
            return chunk.language
    return None


def _apply_speaker_map_to_segments(
    segments: Sequence[Segment], mapping: Dict[str, str]
) -> List[Segment]:
    """Return new segments with speaker labels remapped via mapping."""

    if not mapping:
        return list(segments)

    remapped: List[Segment] = []
    for segment in segments:
        remapped.append(
            Segment(
                speaker=mapping.get(segment.speaker, segment.speaker),
                start=segment.start,
                end=segment.end,
                text=segment.text,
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
    speaker_map: Dict[str, str] | None,
    *,
    rate_per_minute: float,
    duration_seconds: float,
) -> None:
    """Write JSON transcript output."""

    payload = {
        "file": str(file_path),
        "model": "gpt-4o-transcribe-diarize",
        "language": language or "unknown",
        "duration_seconds": duration_seconds,
        "segments": [
            {
                "speaker": segment.speaker,
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
            }
            for segment in segments
        ],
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


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the CLI."""

    args = parse_args(argv)
    _validate_flags(args)
    api_key = _ensure_openai_key()
    _validate_input_files(args.inputs)
    speaker_map: Dict[str, str] = {}
    if args.speaker_map:
        speaker_map = _load_speaker_map(args.speaker_map)
        count = len(speaker_map)
        suffix = "entry" if count == 1 else "entries"
        _log(args.verbose, f"[butts] Loaded speaker map with {count} {suffix}.")

    transcription_results: Dict[Path, List[ChunkTranscript]] = {}

    for file_path in args.inputs:
        plan = _prepare_chunks(
            file_path, args.chunking, args.max_chunk_mb, args.verbose
        )
        try:
            mode = "chunked" if plan.temp_dir else "single"
            _log(
                args.verbose,
                f"[butts] Prepared {len(plan.chunks)} {mode} segment(s) for {file_path.name}.",
            )

            chunk_results: List[ChunkTranscript] = []
            total_chunks = len(plan.chunks)
            for index, chunk in enumerate(plan.chunks, start=1):
                _log(
                    args.verbose,
                    f"[butts] Transcribing chunk {index}/{total_chunks} for {file_path.name}…",
                )
                chunk_result = _transcribe_chunk(
                    chunk,
                    api_key,
                    verbose=args.verbose,
                )
                chunk_results.append(chunk_result)

            transcription_results[file_path] = chunk_results
        finally:
            plan.cleanup()

    merged_results: Dict[Path, Dict[str, Any]] = {}
    total_raw_segments = 0
    for file_path, chunks in transcription_results.items():
        total_raw_segments += sum(len(chunk.segments) for chunk in chunks)
        merged_segments = _merge_chunk_segments(chunks)
        if args.apply_speaker_map and speaker_map:
            merged_segments = _apply_speaker_map_to_segments(
                merged_segments, speaker_map
            )
        merged_results[file_path] = {
            "segments": merged_segments,
            "language": _detect_language(chunks),
            "speaker_map": dict(speaker_map) if speaker_map else None,
        }
        _log(
            args.verbose,
            f"[butts] Merged {len(merged_segments)} segment(s) for {file_path.name}.",
        )

    _ensure_output_dir(args.out)
    rate_per_minute = 0.006  # gpt-4o-transcribe-diarize pricing
    for file_path, data in merged_results.items():
        segments = data["segments"]
        language = data["language"]
        speaker_map_meta = data["speaker_map"] if data["speaker_map"] else None
        duration_seconds = segments[-1].end if segments else 0.0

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
        f"[butts] Retrieved {total_raw_segments} raw segment(s) from OpenAI.",
    )

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
