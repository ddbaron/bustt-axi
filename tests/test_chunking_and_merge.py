"""Tests for chunk planning, segment merging/dedup, and chunk caching."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from butts_cli.backend import transcribe_chunk_cached
from butts_cli.cache import cache_options, load_cached_chunk
from butts_cli.config import resolve_backend_config
from butts_cli.media import chunk_file, chunk_reasons, probe_duration, should_chunk
from butts_cli.models import (
    ChunkInfo,
    ChunkPlan,
    ChunkTranscript,
    CliError,
    ExitCode,
    Segment,
)
from butts_cli.pipeline import run_transcription
from butts_cli.transcript import detect_language, merge_chunk_segments

LOCAL_URL = "http://127.0.0.1:8080/v1"


def test_media_failure_names_the_input_file(tmp_path: Path) -> None:
    media = tmp_path / "broken.webm"
    media.write_bytes(b"not media")
    error = subprocess.CalledProcessError(1, ["ffprobe"], stderr="Invalid data found")

    with patch("butts_cli.media.subprocess.run", side_effect=error):
        with pytest.raises(CliError) as exc_info:
            probe_duration(media)

    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert str(media) in exc_info.value.message
    assert "input file" in exc_info.value.help_line
    assert "doctor" not in exc_info.value.help_line


def test_chunk_reasons_and_should_chunk(tmp_path: Path) -> None:
    audio = tmp_path / "sample.webm"
    audio.write_bytes(b"x" * (2 * 1024 * 1024))

    assert chunk_reasons(audio, 60.0, "none", 1, 30.0) == []
    assert not should_chunk(audio, 60.0, "none", 1, 30.0)

    reasons = chunk_reasons(audio, 120.0, "auto", 1, 90.0)
    assert len(reasons) == 2
    assert "size" in reasons[0]
    assert "duration" in reasons[1]
    assert should_chunk(audio, 120.0, "auto", 1, 90.0)


def test_chunk_file_no_chunking_returns_single_chunk(tmp_path: Path) -> None:
    audio = tmp_path / "short.webm"
    audio.write_bytes(b"x" * 1024)

    plan = chunk_file(audio, 30.0, "auto", 15, 90.0)
    assert len(plan.chunks) == 1
    assert plan.chunks[0].path == audio
    assert plan.chunks[0].start == 0.0
    assert plan.chunks[0].end == 30.0


def test_chunk_file_splits_by_duration_with_overlap(tmp_path: Path) -> None:
    audio = tmp_path / "long.webm"
    audio.write_bytes(b"x" * 100_000)

    def fake_ffmpeg(cmd: list[str], input_path: Path) -> None:
        out_path = Path(cmd[-1])
        out_path.write_bytes(b"chunk-bytes")

    with patch("butts_cli.media.run_subprocess", side_effect=fake_ffmpeg):
        plan = chunk_file(audio, 200.0, "auto", 15, 90.0)

    try:
        assert len(plan.chunks) == 3
        assert plan.chunks[0].start == 0.0
        assert plan.chunks[0].end == pytest.approx(88.5)
        assert plan.chunks[1].start == pytest.approx(85.5)
        assert plan.chunks[1].end == pytest.approx(175.5)
        assert plan.chunks[2].start == pytest.approx(172.5)
        assert plan.chunks[2].end == pytest.approx(200.0)
        for chunk in plan.chunks:
            assert chunk.end - chunk.start <= 90.0 + 0.001
    finally:
        plan.cleanup()
        assert plan.temp_dir is not None and not plan.temp_dir.exists()


def test_chunk_file_rejects_impossible_limits(tmp_path: Path) -> None:
    audio = tmp_path / "huge.webm"
    audio.write_bytes(b"x" * (10 * 1024 * 1024))

    with pytest.raises(CliError) as exc_info:
        chunk_file(audio, 20.0, "auto", 1, 2.0)
    assert "Unable to create chunks" in exc_info.value.message


def test_merge_chunk_segments_deduplicates_and_clamps_overlap(tmp_path: Path) -> None:
    c0 = ChunkInfo(path=tmp_path / "c0.webm", start=0.0, end=10.0)
    c1 = ChunkInfo(path=tmp_path / "c1.webm", start=8.5, end=20.0)

    t0 = ChunkTranscript(
        chunk=c0,
        language="en",
        segments=[
            Segment(speaker="A", start=0.0, end=4.0, text="Hello there."),
            Segment(speaker="B", start=8.6, end=9.8, text="See you soon!"),
        ],
    )
    t1 = ChunkTranscript(
        chunk=c1,
        language="en",
        segments=[
            # Duplicate of previous chunk overlap (different punctuation/case)
            Segment(speaker="B", start=0.1, end=1.5, text="see you soon"),
            # Non-duplicate overlapping slightly with previous end
            Segment(speaker="A", start=1.2, end=3.0, text="Wait one second."),
        ],
    )

    merged = merge_chunk_segments([t1, t0])
    assert len(merged) == 3
    assert merged[0].text == "Hello there."
    assert merged[0].chunk_index == 0
    assert merged[1].text == "See you soon!"
    assert merged[1].start == pytest.approx(8.6)
    assert merged[1].end == pytest.approx(10.0)
    assert merged[2].text == "Wait one second."
    assert merged[2].start == pytest.approx(10.0)
    assert merged[2].end == pytest.approx(11.5)
    assert merged[2].chunk_index == 1
    assert detect_language([t0, t1]) == "en"


def test_merge_chunk_segments_drops_redundant_covered_segment(tmp_path: Path) -> None:
    c0 = ChunkInfo(path=tmp_path / "c0.webm", start=0.0, end=88.5)
    c1 = ChunkInfo(path=tmp_path / "c1.webm", start=85.5, end=100.0)
    t0 = ChunkTranscript(
        chunk=c0,
        segments=[Segment(speaker="A", start=86.0, end=88.5, text="so anyway")],
    )
    t1 = ChunkTranscript(
        chunk=c1,
        segments=[
            Segment(speaker="A", start=0.0, end=1.4, text="so"),
            Segment(speaker="A", start=1.5, end=2.2, text="anyway"),
        ],
    )

    merged = merge_chunk_segments([t0, t1])
    assert [segment.text for segment in merged] == ["so", "so anyway"]
    assert all(segment.start <= segment.end for segment in merged)
    assert merged[1].start == pytest.approx(86.9)
    assert merged[1].end == pytest.approx(88.5)


def test_merge_chunk_segments_keeps_covered_different_speaker_segment(
    tmp_path: Path,
) -> None:
    c0 = ChunkInfo(path=tmp_path / "c0.webm", start=0.0, end=30.0)
    c1 = ChunkInfo(path=tmp_path / "c1.webm", start=28.5, end=40.0)
    t0 = ChunkTranscript(
        chunk=c0,
        segments=[
            Segment(
                speaker="A",
                start=25.0,
                end=30.0,
                text="and then I told him about the project",
            )
        ],
    )
    t1 = ChunkTranscript(
        chunk=c1,
        segments=[Segment(speaker="B", start=0.1, end=1.4, text="wait")],
    )

    merged = merge_chunk_segments([t0, t1])
    assert [segment.speaker for segment in merged] == ["A", "B"]
    assert merged[1].text == "wait"
    assert merged[1].start == pytest.approx(28.6)
    assert merged[1].end == pytest.approx(29.9)
    assert all(segment.start <= segment.end for segment in merged)


def test_merge_chunk_segments_keeps_covered_non_redundant_text(tmp_path: Path) -> None:
    c0 = ChunkInfo(path=tmp_path / "c0.webm", start=0.0, end=30.0)
    c1 = ChunkInfo(path=tmp_path / "c1.webm", start=28.5, end=40.0)
    t0 = ChunkTranscript(
        chunk=c0,
        segments=[
            Segment(
                speaker="A",
                start=25.0,
                end=30.0,
                text="and then I told him about the project",
            )
        ],
    )
    t1 = ChunkTranscript(
        chunk=c1,
        segments=[Segment(speaker="A", start=0.1, end=1.4, text="wait")],
    )

    merged = merge_chunk_segments([t0, t1])
    assert [segment.text for segment in merged] == [
        "and then I told him about the project",
        "wait",
    ]
    assert all(segment.start <= segment.end for segment in merged)


def test_merge_chunk_segments_orders_output_by_start(tmp_path: Path) -> None:
    c0 = ChunkInfo(path=tmp_path / "c0.webm", start=0.0, end=8.0)
    c1 = ChunkInfo(path=tmp_path / "c1.webm", start=5.0, end=20.0)
    t0 = ChunkTranscript(
        chunk=c0,
        segments=[Segment(speaker="A", start=0.0, end=8.0, text="intro")],
    )
    t1 = ChunkTranscript(
        chunk=c1,
        segments=[
            Segment(speaker="A", start=0.0, end=5.0, text="middle part"),
            Segment(speaker="B", start=2.0, end=4.0, text="aside"),
        ],
    )

    merged = merge_chunk_segments([t0, t1])
    assert [segment.start for segment in merged] == [0.0, 7.0, 8.0]
    assert [segment.text for segment in merged] == ["intro", "aside", "middle part"]
    assert all(segment.start <= segment.end for segment in merged)


def test_run_transcription_duration_uses_max_segment_end(tmp_path: Path) -> None:
    source = tmp_path / "meeting.webm"
    source.write_bytes(b"audio")
    c0 = ChunkInfo(path=source, start=0.0, end=30.0)
    c1 = ChunkInfo(path=source, start=28.5, end=40.0)
    plan = ChunkPlan(source=source, chunks=[c0, c1])
    chunk0 = ChunkTranscript(
        chunk=c0,
        language="en",
        segments=[
            Segment(speaker="A", start=0.0, end=5.0, text="Intro"),
            Segment(
                speaker="A",
                start=25.0,
                end=30.0,
                text="and then I told him about the project",
            ),
        ],
    )
    chunk1 = ChunkTranscript(
        chunk=c1,
        language="en",
        segments=[Segment(speaker="B", start=0.1, end=1.4, text="wait")],
    )
    cfg = resolve_backend_config(api_key="test-key", environ={}, home=tmp_path)
    out_dir = tmp_path / "out"

    with (
        patch("butts_cli.pipeline.prepare_chunks", return_value=plan),
        patch(
            "butts_cli.pipeline.transcribe_chunk_cached",
            side_effect=[chunk0, chunk1],
        ),
    ):
        summary = run_transcription(
            inputs=[source],
            out_dir=out_dir,
            output_format="json",
            chunking="auto",
            preprocess_audio="auto",
            large_file_strategy="quality",
            backend_cfg=cfg,
            speaker_map=None,
            apply_speaker_map=False,
            overwrite=False,
            skip_existing=False,
            verbose=False,
            started_at=0.0,
        )

    transcript = json.loads((out_dir / "meeting.json").read_text(encoding="utf-8"))
    assert transcript["duration_seconds"] == 30.0
    assert transcript["pricing"]["estimated_cost_usd"] == pytest.approx(0.003)
    assert summary["files"][0]["duration_seconds"] == 30.0
    assert summary["estimated_cost_usd"] == pytest.approx(0.003)


def test_run_transcription_rejects_inputs_that_share_an_output_path(tmp_path: Path) -> None:
    inputs = []
    for directory in ("a", "b"):
        source = tmp_path / directory / "meeting.webm"
        source.parent.mkdir()
        source.write_bytes(b"audio")
        inputs.append(source)
    cfg = resolve_backend_config(api_key="test-key", environ={}, home=tmp_path)
    out_dir = tmp_path / "out"

    with pytest.raises(CliError) as exc_info:
        run_transcription(
            inputs=inputs,
            out_dir=out_dir,
            output_format="json+txt",
            chunking="auto",
            preprocess_audio="auto",
            large_file_strategy="quality",
            backend_cfg=cfg,
            speaker_map=None,
            apply_speaker_map=False,
            overwrite=True,
            skip_existing=False,
            verbose=False,
            started_at=0.0,
        )

    assert "share output" in exc_info.value.message
    assert not [path for path in out_dir.iterdir() if path.suffix in {".json", ".txt"}]


def test_chunk_cache_reuses_and_invalidates_on_backend_change(tmp_path: Path) -> None:
    source = tmp_path / "meeting.webm"
    source.write_bytes(b"audio-data")
    chunk = ChunkInfo(path=source, start=0.0, end=12.0)
    out_dir = tmp_path / "out"

    class _CountingBackend:
        def __init__(self, cfg) -> None:
            self.config = cfg
            self.calls = 0

        def transcribe(self, ch: ChunkInfo, *, verbose: bool = False) -> ChunkTranscript:
            self.calls += 1
            return ChunkTranscript(
                chunk=ch,
                language="en",
                segments=[Segment(speaker="SPEAKER_0", start=0.0, end=5.0, text="Hi")],
            )

    local_cfg = resolve_backend_config(
        backend="local", base_url=LOCAL_URL, environ={}, home=tmp_path
    )
    backend = _CountingBackend(local_cfg)
    opts = cache_options(
        backend=local_cfg,
        chunking="auto",
        max_chunk_mb=15,
        max_chunk_seconds=90.0,
        preprocess_audio="auto",
    )

    first = transcribe_chunk_cached(
        backend,
        chunk,
        source_file=source,
        out_dir=out_dir,
        chunk_index=0,
        total_chunks=1,
        options=opts,
        overwrite=False,
        verbose=False,
    )
    assert not first.cached
    assert backend.calls == 1

    second = transcribe_chunk_cached(
        backend,
        chunk,
        source_file=source,
        out_dir=out_dir,
        chunk_index=0,
        total_chunks=1,
        options=opts,
        overwrite=False,
        verbose=False,
    )
    assert second.cached
    assert backend.calls == 1

    # Changing model invalidates cache
    other_cfg = resolve_backend_config(
        backend="local", base_url=LOCAL_URL, model="other-model", environ={}, home=tmp_path
    )
    other_opts = cache_options(
        backend=other_cfg,
        chunking="auto",
        max_chunk_mb=15,
        max_chunk_seconds=90.0,
        preprocess_audio="auto",
    )
    third = transcribe_chunk_cached(
        backend,
        chunk,
        source_file=source,
        out_dir=out_dir,
        chunk_index=0,
        total_chunks=1,
        options=other_opts,
        overwrite=False,
        verbose=False,
    )
    assert not third.cached
    assert backend.calls == 2

    # --overwrite bypasses cache
    fourth = transcribe_chunk_cached(
        backend,
        chunk,
        source_file=source,
        out_dir=out_dir,
        chunk_index=0,
        total_chunks=1,
        options=other_opts,
        overwrite=True,
        verbose=False,
    )
    assert not fourth.cached
    assert backend.calls == 3


def test_cached_chunk_normalizes_null_text(tmp_path: Path) -> None:
    chunk_file = tmp_path / "chunk.webm"
    chunk_file.write_bytes(b"audio")
    chunk = ChunkInfo(path=chunk_file, start=0.0, end=1.0)
    cache_path = tmp_path / "chunk-000.json"
    cache_path.write_text(
        json.dumps(
            {
                "metadata": {},
                "language": "en",
                "segments": [{"speaker": "SPEAKER_0", "start": 0.0, "end": 1.0, "text": None}],
            }
        ),
        encoding="utf-8",
    )

    transcript = load_cached_chunk(cache_path, {}, chunk, verbose=False)
    assert transcript is not None
    assert [segment.text for segment in transcript.segments] == [""]


@pytest.mark.parametrize(
    "segments",
    [
        [{"speaker": "SPEAKER_0", "start": -1.0, "end": 1.0, "text": "Hi"}],
        [{"speaker": "SPEAKER_0", "start": 2.0, "end": 1.0, "text": "Hi"}],
        [
            {
                "speaker": "SPEAKER_0",
                "start": 0.0,
                "end": 1.0,
                "text": "Hi",
                "chunk_index": -1,
            }
        ],
    ],
)
def test_cached_chunk_rejects_invalid_timings(tmp_path: Path, segments: list) -> None:
    chunk_file = tmp_path / "chunk.webm"
    chunk_file.write_bytes(b"audio")
    chunk = ChunkInfo(path=chunk_file, start=0.0, end=1.0)
    cache_path = tmp_path / "chunk-000.json"
    cache_path.write_text(
        json.dumps({"metadata": {}, "language": "en", "segments": segments}),
        encoding="utf-8",
    )

    assert load_cached_chunk(cache_path, {}, chunk, verbose=False) is None
