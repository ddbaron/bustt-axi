# butts – Diarized & Local Transcription CLI

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`butts` is an agent-friendly (AXI) Python CLI that transcribes `.webm`, `.mp4`, `.mp3`, `.m4a`, and `.wav` recordings into structured JSON and/or TXT transcripts. It defaults to OpenAI's `gpt-4o-transcribe-diarize` for speaker-labeled transcripts and supports configurable local OpenAI-compatible STT endpoints (such as self-hosted Parakeet on Tailscale) at zero API cost.

## Features
- **AXI-compliant agent interface:** compact TOON output on stdout, structured stdout errors with exit codes (`0` ok, `1` failure, `2` usage), content-first home view on bare `butts`, fast `--version`, and progress logs isolated to stderr.
- **OpenAI diarization (default) & local STT:** switch to a self-hosted OpenAI-compatible `/v1/audio/transcriptions` endpoint via `--backend local`, `--base-url`, `--model`, environment variables, or `~/.config/butts/config.json`.
- **Automatic audio preprocessing & chunking:** extracts compact 32 kbps mono Opus audio (`--preprocess-audio auto`) and chunks by both size (`--max-chunk-mb`) and duration (`--max-chunk-seconds`) with 1.5 s overlaps and deduplication.
- **Resumable chunk cache:** completed chunks are cached under `transcripts/.butts-cache/` and reused on rerun unless `--overwrite` or backend/chunking options change.
- **Speaker reconciliation:** 3-layer speaker maps (`global` < `chunks` < `windows`), `--inspect-speakers`, and offline `--remap-only`.

## Requirements
- Python 3.10+ (3.11+ recommended via `uv`).
- `uv` (https://github.com/astral-sh/uv) for environment management.
- `ffmpeg`/`ffprobe` installed and on your `$PATH`.
- `OPENAI_API_KEY` for the default OpenAI backend (never sent to non-OpenAI endpoints; local endpoints need no key unless you pass one explicitly).

## Quick Start
```bash
git clone https://github.com/ddbaron/butts.git
cd butts

# Install environment and dev tools via uv
uv sync

# Show live backend status and recent transcripts (AXI home view)
uv run butts

# Transcribe with OpenAI diarization (default)
OPENAI_API_KEY=sk-your-key \
uv run butts path/to/video.mp4 --out transcripts --format json+txt --verbose

# Transcribe with local OpenAI-compatible STT (no API key, $0 cost)
uv run butts path/to/memo.mp4 --backend local --out transcripts --format json+txt
```

## Local Speech-to-Text Configuration
`butts` supports self-hosted OpenAI-compatible `/v1/audio/transcriptions` endpoints via flags, environment variables, or `~/.config/butts/config.json` (precedence: flags > env > config > defaults).

The `--backend local` preset defaults to `http://127.0.0.1:8080/v1` (model `tdt-0.6b-v3-f16`, no API key, `verbose_json` with single unlabelled speaker `SPEAKER_0`, chunk limits `15 MiB` / `90 s`, and `$0.00/min` pricing metadata). To point `--backend local` at a remote or self-hosted server, set `base_url` in `~/.config/butts/config.json`, or override it with `BUTTS_BASE_URL` (or `OPENAI_API_BASE`) or `--base-url`. Transcribe with the default local endpoint:

```bash
uv run butts recording.webm --backend local --out transcripts
```

Ambient `OPENAI_API_KEY` is only sent to `api.openai.com`. For a secured local endpoint, pass an explicit key with `--api-key` or `BUTTS_API_KEY`, or configure `api_key` together with the non-OpenAI `backend` / `base_url` in the config file.

For a custom endpoint or a future local speaker-labelling endpoint that supports `diarized_json`:

```bash
uv run butts recording.webm \
  --base-url http://127.0.0.1:8081/v1 \
  --model my-diarizer-model \
  --diarize
```

Optional `~/.config/butts/config.json` (or `--config <path>` / `BUTTS_CONFIG`):
```json
{
  "backend": "local",
  "base_url": "http://127.0.0.1:8080/v1",
  "model": "tdt-0.6b-v3-f16",
  "diarize": false,
  "max_chunk_mb": 15,
  "max_chunk_seconds": 90
}
```

Environment overrides: `BUTTS_BACKEND`, `BUTTS_BASE_URL` (or `OPENAI_API_BASE`), `BUTTS_MODEL`, `BUTTS_API_KEY` (explicit key for any endpoint), `OPENAI_API_KEY` (OpenAI endpoints only), `BUTTS_DIARIZE`, `BUTTS_MAX_CHUNK_MB`, `BUTTS_MAX_CHUNK_SECONDS`, `BUTTS_CONFIG`.

## Agent Discovery (Skill)
`butts` is an on-demand transcription tool and does not install ambient session hooks. An installable Agent Skill is provided at `.agents/skills/butts/SKILL.md` for on-demand discovery in Claude Code, Codex, Pi, and agy.

## Speaker Maps and Remapping
Flat speaker maps map raw labels to display names:
```json
{
  "A": "Derek",
  "B": "Kelly"
}
```

For chunked runs where labels shift, use the 3-layer form (`global` < `chunks` < `windows`, most specific wins):
```json
{
  "global": { "A": "Derek", "B": "Kelly" },
  "chunks": { "1": { "A": "Kelly", "B": "Derek" } },
  "windows": [
    { "start": 1500, "end": 2000, "map": { "A": "Kelly" } }
  ]
}
```

Inspect labels by chunk, then remap an existing transcript offline:
```bash
uv run butts transcripts/meeting.json --inspect-speakers
uv run butts transcripts/meeting.json \
  --remap-only \
  --speaker-map speaker_map.json \
  --out transcripts/remapped \
  --format json+txt \
  --overwrite
```

## Development Workflow
```bash
uv sync
uv run ruff check src tests scripts
python3 scripts/check_file_size.py
uv run pytest
uv build
```

## Project Structure
- `src/butts_cli/cli.py` – CLI parsing, fast `--version` path, AXI dispatch and error handling.
- `src/butts_cli/axi.py` – AXI home, help, doctor, and result summary documents.
- `src/butts_cli/backend.py` – Pluggable `TranscriptionBackend` and OpenAI-compatible HTTP client.
- `src/butts_cli/config.py` – Backend configuration resolution (flags, env, config file).
- `src/butts_cli/media.py` – FFmpeg/ffprobe probing, mono Opus preprocessing, and chunking.
- `src/butts_cli/cache.py` – Resumable per-chunk JSON cache.
- `src/butts_cli/speakers.py` – 3-layer speaker map loading, resolution, and inspection.
- `src/butts_cli/transcript.py` – Segment merging/dedup, JSON/TXT writers, and `--remap-only`.
- `src/butts_cli/pipeline.py` – End-to-end transcription orchestration.
- `src/butts_cli/output.py` – TOON output boundary, secret redaction, stderr logging.
- `src/butts_cli/models.py` – Dataclasses, constants, and `CliError`/`ExitCode`.
- `scripts/check_file_size.py` – Source line-count guard (warn > 500, error >= 1000).
- `tests/` – Offline pytest suite.

## License
This project is licensed under the [MIT License](LICENSE). Feel free to fork, modify, and distribute per the license terms.
