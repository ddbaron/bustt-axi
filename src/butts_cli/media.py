"""FFmpeg/ffprobe media probing, audio preprocessing, and chunking."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from .models import (
    AUDIO_PREPROCESS_BITRATE,
    AUDIO_PREPROCESS_SUFFIX,
    CHUNK_OVERLAP_SECONDS,
    MIN_CHUNK_CORE_SECONDS,
    ChunkInfo,
    ChunkPlan,
    failure,
)
from .output import log_verbose


def run_subprocess(cmd: Sequence[str], input_path: Path) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command for input_path and return the completed process."""

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise failure(
            f"Required command not found: {cmd[0]!r}.",
            "Install ffmpeg/ffprobe and ensure it is on your PATH.",
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise failure(
            f"Could not process media for {input_path} with {cmd[0]} "
            f"(exit code {exc.returncode}).",
            "Verify the input file is readable and valid media, then retry.",
        ) from exc

    return result


def probe_duration(path: Path) -> float:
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
    result = run_subprocess(cmd, path)
    output = result.stdout.strip()
    try:
        duration = float(output)
    except ValueError as exc:
        raise failure(
            f"Could not read a numeric duration for {path}.",
            "Verify the input file is valid audio or video media.",
        ) from exc

    if duration <= 0:
        raise failure(
            "ffprobe returned a non-positive duration.",
            "Verify the input file contains non-empty audio.",
        )

    return duration


def file_size_mb(path: Path) -> float:
    """Return file size in mebibytes for user-facing logs."""

    return path.stat().st_size / 1024 / 1024


def has_video_stream(path: Path) -> bool:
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
    result = run_subprocess(cmd, path)
    return bool(result.stdout.strip())


def should_preprocess_audio(path: Path, preprocess_audio: str, max_chunk_mb: int) -> bool:
    """Determine whether to extract compressed mono audio before chunking."""

    if preprocess_audio == "never":
        return False

    if preprocess_audio == "always":
        return True

    limit_bytes = max_chunk_mb * 1024 * 1024
    return path.stat().st_size > limit_bytes or has_video_stream(path)


def preprocess_audio(path: Path, temp_dir: Path, verbose: bool = False) -> Path:
    """Extract upload-friendly mono Opus audio into the temporary directory."""

    out_file = temp_dir / f"{path.stem}{AUDIO_PREPROCESS_SUFFIX}"
    log_verbose(
        verbose,
        f"[bustt-axi] Preprocessing audio for {path.name} -> {out_file.name} "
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
    run_subprocess(cmd, path)
    return out_file


def chunk_reasons(
    path: Path,
    duration: float,
    chunking: str,
    max_chunk_mb: int,
    max_chunk_seconds: float,
) -> list[str]:
    """Return user-facing reasons a file needs chunking."""

    if chunking == "none":
        return []

    reasons: list[str] = []
    size_bytes = path.stat().st_size
    limit_bytes = max_chunk_mb * 1024 * 1024
    if size_bytes > limit_bytes:
        reasons.append(f"size {file_size_mb(path):.2f} MiB exceeds {max_chunk_mb} MiB")

    if duration > max_chunk_seconds:
        reasons.append(f"duration {duration:.2f}s exceeds {max_chunk_seconds:.2f}s")

    return reasons


def should_chunk(
    path: Path,
    duration: float,
    chunking: str,
    max_chunk_mb: int,
    max_chunk_seconds: float,
) -> bool:
    """Determine whether the file should be chunked."""

    return bool(chunk_reasons(path, duration, chunking, max_chunk_mb, max_chunk_seconds))


def chunk_file(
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
    reasons = chunk_reasons(path, duration, chunking, max_chunk_mb, max_chunk_seconds)

    if not reasons:
        return ChunkPlan(
            source=source or path,
            chunks=[ChunkInfo(path=path, start=0.0, end=duration)],
            temp_dir=temp_dir,
        )

    bytes_per_second = size_bytes / duration
    if bytes_per_second <= 0:
        raise failure(
            "Unable to determine bytes per second for chunking.",
            "Verify the input file is non-empty.",
        )

    overlap_budget = CHUNK_OVERLAP_SECONDS * 2
    size_limited_duration = limit_bytes / bytes_per_second
    chunk_duration = min(
        size_limited_duration - overlap_budget,
        max_chunk_seconds - overlap_budget,
    )
    if chunk_duration < MIN_CHUNK_CORE_SECONDS:
        raise failure(
            "Unable to create chunks within both upload size and duration limits.",
            "Increase --max-chunk-mb or --max-chunk-seconds, or use --preprocess-audio always.",
        )

    log_verbose(
        verbose,
        f"[bustt-axi] Chunking {path.name} because {'; '.join(reasons)}. "
        f"Target core chunk duration: {chunk_duration:.2f}s "
        f"(max actual chunk duration: {max_chunk_seconds:.2f}s, "
        f"max chunk size: {max_chunk_mb} MiB).",
    )

    if temp_dir is None:
        temp_dir = Path(tempfile.mkdtemp(prefix="butts_chunks_"))
    chunks: list[ChunkInfo] = []
    start = 0.0
    index = 0

    while start < duration:
        end = min(start + chunk_duration, duration)
        chunk_start = 0.0 if index == 0 else max(0.0, start - CHUNK_OVERLAP_SECONDS)
        chunk_end = duration if end >= duration else min(duration, end + CHUNK_OVERLAP_SECONDS)
        out_file = temp_dir / f"{path.stem}_chunk{index:03d}{path.suffix}"
        planned_duration = chunk_end - chunk_start
        estimated_size_mb = (bytes_per_second * planned_duration) / 1024 / 1024

        log_verbose(
            verbose,
            f"[bustt-axi] Creating chunk {index}: {chunk_start:.2f}s–{chunk_end:.2f}s "
            f"({planned_duration:.2f}s, estimated {estimated_size_mb:.2f} MiB) -> {out_file.name}",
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
        run_subprocess(cmd, source or path)

        chunk_size_bytes = out_file.stat().st_size
        if chunk_size_bytes > limit_bytes:
            raise failure(
                f"Created chunk {out_file.name} is {file_size_mb(out_file):.2f} MiB, "
                f"which exceeds --max-chunk-mb={max_chunk_mb}.",
                "Increase --max-chunk-mb or use --preprocess-audio always.",
            )

        if planned_duration > max_chunk_seconds + 0.001:
            raise failure(
                f"Created chunk {out_file.name} is {planned_duration:.2f}s, "
                f"which exceeds --max-chunk-seconds={max_chunk_seconds:.2f}.",
                "Increase --max-chunk-seconds.",
            )

        log_verbose(
            verbose,
            f"[bustt-axi] Chunk {index} ready: {file_size_mb(out_file):.2f} MiB, "
            f"{planned_duration:.2f}s.",
        )

        chunks.append(ChunkInfo(path=out_file, start=chunk_start, end=chunk_end))
        index += 1
        start = end

    return ChunkPlan(source=source or path, chunks=chunks, temp_dir=temp_dir)


def prepare_chunks(
    path: Path,
    chunking: str,
    max_chunk_mb: int,
    max_chunk_seconds: float,
    preprocess_audio_mode: str,
    verbose: bool,
) -> ChunkPlan:
    """Probe duration and create a chunk plan."""

    temp_dir: Path | None = None
    input_path = path

    try:
        if should_preprocess_audio(path, preprocess_audio_mode, max_chunk_mb):
            temp_dir = Path(tempfile.mkdtemp(prefix="butts_audio_"))
            input_path = preprocess_audio(path, temp_dir, verbose)
            duration = probe_duration(input_path)
            log_verbose(
                verbose,
                f"[bustt-axi] Preprocessed audio is {file_size_mb(input_path):.2f} MiB, "
                f"{duration:.2f}s.",
            )
        else:
            duration = probe_duration(input_path)

        return chunk_file(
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
