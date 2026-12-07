"""End-to-end transcription pipeline orchestration."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .axi import transcribe_summary_document
from .backend import create_backend, transcribe_chunk_cached
from .cache import cache_options
from .media import prepare_chunks
from .models import BackendConfig, ChunkTranscript, SpeakerMap, failure
from .output import format_elapsed, log_verbose
from .speakers import apply_speaker_map_to_segments, has_speaker_map_entries
from .transcript import (
    build_output_paths,
    check_overwrite,
    detect_language,
    ensure_output_dir,
    merge_chunk_segments,
    write_json_output,
    write_txt_output,
)


def run_transcription(
    *,
    inputs: Sequence[Path],
    out_dir: Path,
    output_format: str,
    chunking: str,
    preprocess_audio: str,
    large_file_strategy: str,
    backend_cfg: BackendConfig,
    speaker_map: SpeakerMap | None,
    apply_speaker_map: bool,
    overwrite: bool,
    skip_existing: bool,
    verbose: bool,
    started_at: float,
) -> dict[str, object]:
    """Run chunking, cached transcription, merging, and transcript file output."""

    ensure_output_dir(out_dir)
    options = cache_options(
        backend=backend_cfg,
        chunking=chunking,
        max_chunk_mb=backend_cfg.max_chunk_mb,
        max_chunk_seconds=backend_cfg.max_chunk_seconds,
        preprocess_audio=preprocess_audio,
    )
    log_verbose(
        verbose,
        f"[bustt-axi] Backend={backend_cfg.name} model={backend_cfg.model} "
        f"diarize={backend_cfg.diarize} strategy={large_file_strategy} "
        f"(preprocess-audio={preprocess_audio}, chunking={chunking}, "
        f"max-chunk-mb={backend_cfg.max_chunk_mb}, "
        f"max-chunk-seconds={backend_cfg.max_chunk_seconds:g}).",
    )

    formats = output_format.split("+")
    skipped_outputs: dict[Path, list[str]] = {}
    output_owners: dict[Path, Path] = {}
    for file_path in dict.fromkeys(inputs):
        skipped = []
        for kind in formats:
            path = build_output_paths(out_dir, file_path)[kind]
            previous = output_owners.setdefault(path, file_path)
            if file_path != previous:
                raise failure(
                    f"Inputs {previous} and {file_path} share output {path}.",
                    "Run the inputs separately with distinct --out directories.",
                )
            if not check_overwrite(path, overwrite, skip_existing, verbose):
                skipped.append(str(path))
        skipped_outputs[file_path] = skipped

    pending = [path for path, skipped in skipped_outputs.items() if len(skipped) < len(formats)]
    if pending and backend_cfg.require_api_key and not backend_cfg.api_key:
        raise failure(
            "OPENAI_API_KEY environment variable must be set for the OpenAI backend.",
            "Export OPENAI_API_KEY=..., pass --api-key, or use `--backend local`.",
        )

    backend = create_backend(backend_cfg)
    transcription_results: dict[Path, list[ChunkTranscript]] = {}

    for file_path in pending:
        file_started_at = time.perf_counter()
        plan = prepare_chunks(
            file_path,
            chunking,
            backend_cfg.max_chunk_mb,
            backend_cfg.max_chunk_seconds,
            preprocess_audio,
            verbose,
        )
        try:
            mode = "chunked" if len(plan.chunks) > 1 else "single"
            log_verbose(
                verbose,
                f"[bustt-axi] Prepared {len(plan.chunks)} {mode} chunk(s) for {file_path.name}.",
            )
            chunk_results: list[ChunkTranscript] = []
            total_chunks = len(plan.chunks)
            for index, chunk in enumerate(plan.chunks, start=1):
                chunk_started_at = time.perf_counter()
                log_verbose(
                    verbose,
                    f"[bustt-axi] Transcribing chunk {index}/{total_chunks} for {file_path.name}…",
                )
                chunk_result = transcribe_chunk_cached(
                    backend,
                    chunk,
                    source_file=file_path,
                    out_dir=out_dir,
                    chunk_index=index - 1,
                    total_chunks=total_chunks,
                    options=options,
                    overwrite=overwrite,
                    verbose=verbose,
                )
                chunk_results.append(chunk_result)
                source = "cache" if chunk_result.cached else backend_cfg.name
                log_verbose(
                    verbose,
                    f"[bustt-axi] Chunk {index}/{total_chunks} for {file_path.name} "
                    f"completed from {source} in "
                    f"{format_elapsed(time.perf_counter() - chunk_started_at)} "
                    f"with {len(chunk_result.segments)} segment(s).",
                )
            transcription_results[file_path] = chunk_results
            log_verbose(
                verbose,
                f"[bustt-axi] Finished transcription for {file_path.name} in "
                f"{format_elapsed(time.perf_counter() - file_started_at)}.",
            )
        finally:
            plan.cleanup()

    file_summaries: list[dict[str, Any]] = []
    total_duration_seconds = 0.0
    for file_path, skipped in skipped_outputs.items():
        if file_path not in transcription_results:
            file_summaries.append(
                {
                    "input": str(file_path),
                    "written": [],
                    "skipped": skipped,
                    "segments": None,
                    "speakers": None,
                    "duration_seconds": None,
                    "chunks": 0,
                }
            )
            continue
        chunks = transcription_results[file_path]
        merged_segments = merge_chunk_segments(chunks)
        if apply_speaker_map and speaker_map is not None and has_speaker_map_entries(speaker_map):
            merged_segments = apply_speaker_map_to_segments(merged_segments, speaker_map)

        language = detect_language(chunks)
        duration_seconds = max((segment.end for segment in merged_segments), default=0.0)
        total_duration_seconds += duration_seconds

        outputs = build_output_paths(out_dir, file_path)
        written: list[str] = []
        if "json" in formats and str(outputs["json"]) not in skipped:
            if check_overwrite(outputs["json"], overwrite, skip_existing, verbose):
                write_json_output(
                    outputs["json"],
                    file_path,
                    merged_segments,
                    language,
                    speaker_map.raw if speaker_map else None,
                    model=backend_cfg.model,
                    rate_per_minute=backend_cfg.rate_per_minute_usd,
                    duration_seconds=duration_seconds,
                    diarized=backend_cfg.diarize,
                )
                written.append(str(outputs["json"]))
                log_verbose(verbose, f"[bustt-axi] Wrote JSON transcript to {outputs['json']}")
            else:
                skipped.append(str(outputs["json"]))

        if "txt" in formats and str(outputs["txt"]) not in skipped:
            if check_overwrite(outputs["txt"], overwrite, skip_existing, verbose):
                write_txt_output(outputs["txt"], merged_segments)
                written.append(str(outputs["txt"]))
                log_verbose(verbose, f"[bustt-axi] Wrote text transcript to {outputs['txt']}")
            else:
                skipped.append(str(outputs["txt"]))

        speakers = sorted({seg.speaker for seg in merged_segments})
        file_summaries.append(
            {
                "input": str(file_path),
                "written": written,
                "skipped": skipped,
                "duration_seconds": round(duration_seconds, 2),
                "segments": len(merged_segments),
                "speakers": len(speakers),
                "chunks": len(chunks),
            }
        )

    total_chunks = sum(len(chunks) for chunks in transcription_results.values())
    cache_hits = sum(
        1 for chunks in transcription_results.values() for chunk in chunks if chunk.cached
    )
    estimated_cost = round((total_duration_seconds / 60) * backend_cfg.rate_per_minute_usd, 3)
    log_verbose(
        verbose,
        f"[bustt-axi] Summary: files={len(transcription_results)}, chunks={total_chunks}, "
        f"api_requests={total_chunks - cache_hits}, cache_hits={cache_hits}, "
        f"transcript_duration={total_duration_seconds:.2f}s, "
        f"estimated_cost_usd={estimated_cost:.3f}, "
        f"elapsed={format_elapsed(time.perf_counter() - started_at)}.",
    )
    return transcribe_summary_document(
        backend=backend_cfg,
        files=file_summaries,
        total_chunks=total_chunks,
        cache_hits=cache_hits,
        total_duration_seconds=total_duration_seconds,
        estimated_cost_usd=estimated_cost,
    )
