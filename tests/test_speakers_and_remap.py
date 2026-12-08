"""Tests for 3-layer speaker maps, --remap-only, and --inspect-speakers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from butts_cli.models import CliError, ExitCode, Segment
from butts_cli.speakers import (
    apply_speaker_map_to_segments,
    inspect_transcript_speakers,
    load_speaker_map,
)
from butts_cli.transcript import remap_existing_transcripts


def test_three_layer_speaker_map_precedence(tmp_path: Path) -> None:
    map_file = tmp_path / "map.json"
    map_file.write_text(
        json.dumps(
            {
                "global": {"A": "Alice", "B": "Bob"},
                "chunks": {"1": {"A": "Bob", "B": "Alice"}},
                "windows": [{"start": 100, "end": 150, "map": {"A": "Charlie"}}],
            }
        ),
        encoding="utf-8",
    )

    speaker_map = load_speaker_map(map_file)
    segments = [
        Segment(speaker="A", start=0.0, end=10.0, text="Chunk 0 global", chunk_index=0),
        Segment(speaker="A", start=50.0, end=60.0, text="Chunk 1 override", chunk_index=1),
        Segment(speaker="A", start=110.0, end=120.0, text="Window override", chunk_index=1),
    ]

    remapped = apply_speaker_map_to_segments(segments, speaker_map)
    assert [seg.speaker for seg in remapped] == ["Alice", "Bob", "Charlie"]
    assert all(seg.raw_speaker == "A" for seg in remapped)
    assert [seg.chunk_index for seg in remapped] == [0, 1, 1]


def test_flat_and_window_list_speaker_maps(tmp_path: Path) -> None:
    flat_file = tmp_path / "flat.json"
    flat_file.write_text(json.dumps({"A": "Derek", "B": "Kelly"}), encoding="utf-8")
    flat_map = load_speaker_map(flat_file)
    assert flat_map.global_map == {"A": "Derek", "B": "Kelly"}

    win_file = tmp_path / "win.json"
    win_file.write_text(
        json.dumps([{"start": 0, "end": 30, "map": {"A": "Host"}}]),
        encoding="utf-8",
    )
    win_map = load_speaker_map(win_file)
    assert len(win_map.windows) == 1


def test_invalid_speaker_map_raises_cli_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps({"windows": [{"start": 10, "end": 5, "map": {"A": "X"}}]}))

    with pytest.raises(CliError) as exc_info:
        load_speaker_map(bad_file)
    assert "greater than start" in exc_info.value.message


def test_remap_existing_transcripts_preserves_model_and_pricing(tmp_path: Path) -> None:
    transcript = tmp_path / "call.json"
    transcript.write_text(
        json.dumps(
            {
                "file": "call.webm",
                "model": "tdt-0.6b-v3-f16",
                "diarized": False,
                "language": "en",
                "duration_seconds": 120.0,
                "segments": [
                    {
                        "speaker": "SPEAKER_0",
                        "start": 0.0,
                        "end": 5.0,
                        "text": "Hello",
                        "chunk_index": 0,
                    }
                ],
                "pricing": {"rate_per_minute_usd": 0.0, "estimated_cost_usd": 0.0},
            }
        ),
        encoding="utf-8",
    )
    map_file = tmp_path / "map.json"
    map_file.write_text(json.dumps({"SPEAKER_0": "Derek"}), encoding="utf-8")
    speaker_map = load_speaker_map(map_file)

    out_dir = tmp_path / "remapped"
    results = remap_existing_transcripts(
        [transcript],
        out_dir,
        "json+txt",
        speaker_map,
        overwrite=False,
        skip_existing=False,
        verbose=False,
    )
    assert len(results) == 1
    assert len(results[0]["written"]) == 2

    remapped_json = json.loads((out_dir / "call.json").read_text(encoding="utf-8"))
    assert remapped_json["model"] == "tdt-0.6b-v3-f16"
    assert remapped_json["diarized"] is False
    assert remapped_json["pricing"]["rate_per_minute_usd"] == 0.0
    assert remapped_json["pricing"]["estimated_cost_usd"] == 0.0
    assert remapped_json["segments"][0]["speaker"] == "Derek"
    assert remapped_json["segments"][0]["raw_speaker"] == "SPEAKER_0"

    remapped_txt = (out_dir / "call.txt").read_text(encoding="utf-8")
    assert "Derek: Hello" in remapped_txt

    # Idempotent skip-existing
    skipped = remap_existing_transcripts(
        [transcript],
        out_dir,
        "json+txt",
        speaker_map,
        overwrite=False,
        skip_existing=True,
        verbose=False,
    )
    assert skipped[0]["written"] == []
    assert len(skipped[0]["skipped"]) == 2


@pytest.mark.parametrize(("overwrite", "skip_existing"), [(True, False), (False, True)])
def test_remap_rejects_inputs_that_share_an_output_path(
    tmp_path: Path, overwrite: bool, skip_existing: bool
) -> None:
    inputs = []
    for directory, text in (("a", "First call"), ("b", "Second call")):
        transcript = tmp_path / directory / "call.json"
        transcript.parent.mkdir()
        transcript.write_text(
            json.dumps(
                {
                    "file": f"{directory}/call.webm",
                    "segments": [{"speaker": "A", "start": 0.0, "end": 1.0, "text": text}],
                }
            ),
            encoding="utf-8",
        )
        inputs.append(transcript)
    map_file = tmp_path / "map.json"
    map_file.write_text(json.dumps({"A": "Alice"}), encoding="utf-8")
    speaker_map = load_speaker_map(map_file)
    out_dir = tmp_path / "out"

    with pytest.raises(CliError) as exc_info:
        remap_existing_transcripts(
            inputs,
            out_dir,
            "json+txt",
            speaker_map,
            overwrite=overwrite,
            skip_existing=skip_existing,
            verbose=False,
        )

    assert "share output" in exc_info.value.message
    assert not [path for path in out_dir.iterdir() if path.suffix in {".json", ".txt"}]


def test_remap_duration_fallback_uses_max_segment_end(tmp_path: Path) -> None:
    transcript = tmp_path / "call.json"
    transcript.write_text(
        json.dumps(
            {
                "file": "call.webm",
                "language": "en",
                "segments": [
                    {"speaker": "A", "start": 25.0, "end": 30.0, "text": "Earlier"},
                    {"speaker": "B", "start": 28.6, "end": 29.9, "text": "Overlap"},
                ],
                "pricing": {"rate_per_minute_usd": 0.0},
            }
        ),
        encoding="utf-8",
    )
    map_file = tmp_path / "map.json"
    map_file.write_text(json.dumps({"A": "Alice"}), encoding="utf-8")
    speaker_map = load_speaker_map(map_file)
    out_dir = tmp_path / "out"

    remap_existing_transcripts(
        [transcript],
        out_dir,
        "json",
        speaker_map,
        overwrite=False,
        skip_existing=False,
        verbose=False,
    )

    remapped = json.loads((out_dir / "call.json").read_text(encoding="utf-8"))
    assert remapped["duration_seconds"] == 30.0


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"duration_seconds": "n/a"}, "duration_seconds"),
        ({"duration_seconds": -1.0}, "duration_seconds"),
        ({"pricing": {"rate_per_minute_usd": "free"}}, "pricing.rate_per_minute_usd"),
        ({"pricing": {"rate_per_minute_usd": -0.006}}, "pricing.rate_per_minute_usd"),
    ],
)
def test_remap_rejects_invalid_numeric_transcript_fields(
    tmp_path: Path, overrides: dict, field: str
) -> None:
    payload = {
        "file": "call.webm",
        "language": "en",
        "duration_seconds": 5.0,
        "segments": [{"speaker": "SPEAKER_0", "start": 0.0, "end": 5.0, "text": "Hello"}],
        "pricing": {"rate_per_minute_usd": 0.0, "estimated_cost_usd": 0.0},
    }
    payload.update(overrides)
    transcript = tmp_path / "call.json"
    transcript.write_text(json.dumps(payload), encoding="utf-8")
    map_file = tmp_path / "map.json"
    map_file.write_text(json.dumps({"SPEAKER_0": "Derek"}), encoding="utf-8")
    speaker_map = load_speaker_map(map_file)

    with pytest.raises(CliError) as exc_info:
        remap_existing_transcripts(
            [transcript],
            tmp_path / "out",
            "json",
            speaker_map,
            overwrite=True,
            skip_existing=False,
            verbose=False,
        )
    error = exc_info.value
    assert error.exit_code == ExitCode.FAILURE
    assert field in error.message


def test_inspect_transcript_speakers_groups_chunks_and_handles_empty(tmp_path: Path) -> None:
    populated = tmp_path / "meeting.json"
    populated.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "speaker": "Derek",
                        "raw_speaker": "A",
                        "start": 0.0,
                        "end": 2.0,
                        "text": "First line from A",
                        "chunk_index": 0,
                    },
                    {
                        "speaker": "B",
                        "start": 2.0,
                        "end": 4.0,
                        "text": "Reply from B",
                        "chunk_index": 0,
                    },
                    {
                        "speaker": "A",
                        "start": 100.0,
                        "end": 102.0,
                        "text": "Unassigned chunk line",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"segments": []}), encoding="utf-8")

    inspections = inspect_transcript_speakers([populated, empty])
    assert len(inspections) == 2
    assert inspections[0]["segments"] == 3
    chunks = inspections[0]["chunks"]
    assert [c["chunk"] for c in chunks] == ["0", "unassigned"]
    assert chunks[0]["speakers"][0]["speaker"] == "A"
    assert chunks[0]["speakers"][0]["segments"] == 1
    assert "First line from A" in chunks[0]["speakers"][0]["examples"]

    assert inspections[1]["segments"] == 0
    assert inspections[1]["chunks"] == []
