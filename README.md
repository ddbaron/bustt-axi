# bustt-axi – Diarized & Local Transcription CLI

[![PyPI](https://img.shields.io/pypi/v/bustt-axi)](https://pypi.org/project/bustt-axi/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`bustt-axi` is an agent-friendly (AXI) Python CLI that transcribes `.webm`, `.mp4`, `.mp3`, `.m4a`, and `.wav` recordings into structured JSON and/or TXT transcripts. It defaults to OpenAI's `gpt-4o-transcribe-diarize` for speaker-labeled transcripts and supports configurable local OpenAI-compatible STT endpoints (such as self-hosted Parakeet on Tailscale) at zero API cost.

## Features
- **AXI-compliant agent interface:** compact TOON output on stdout, structured stdout errors with exit codes (`0` ok, `1` failure, `2` usage), content-first home view on bare `bustt-axi`, fast `--version`, and progress logs isolated to stderr.
- **OpenAI diarization (default) & local STT:** switch to a self-hosted OpenAI-compatible `/v1/audio/transcriptions` endpoint via `--backend local`, `--base-url`, `--model`, environment variables, or `~/.config/bustt-axi/config.json`.
- **Automatic audio preprocessing & chunking:** extracts compact 32 kbps mono Opus audio (`--preprocess-audio auto`) and chunks by both size (`--max-chunk-mb`) and duration (`--max-chunk-seconds`) with 1.5 s overlaps and deduplication.
- **Resumable chunk cache:** completed chunks are cached under `transcripts/.butts-cache/` and reused on rerun unless `--overwrite` or backend/chunking options change.
- **Speaker reconciliation:** 3-layer speaker maps (`global` < `chunks` < `windows`), `--inspect-speakers`, and offline `--remap-only`.

## Requirements
- Python 3.10+ (3.11+ recommended via `uv`).
- `uv` (https://github.com/astral-sh/uv) for environment management.
- `ffmpeg`/`ffprobe` installed and on your `$PATH`.
- `OPENAI_API_KEY` for the default OpenAI backend (never sent to non-OpenAI endpoints; local endpoints need no key unless you pass one explicitly).

## Quick Start
The package and command were renamed from `butts` to `bustt-axi`.

Install from [PyPI](https://pypi.org/project/bustt-axi/):

```bash
uv tool install bustt-axi
```

Or work from a source checkout:

```bash
git clone https://github.com/ddbaron/bustt-axi.git
cd bustt-axi

# Install environment and dev tools via uv
uv sync

# Show live backend status, recent transcripts, and session summaries (AXI home view)
uv run bustt-axi

# Transcribe with OpenAI diarization (default)
OPENAI_API_KEY=sk-your-key \
uv run bustt-axi path/to/video.mp4 --out transcripts --format json+txt --verbose

# Transcribe with local OpenAI-compatible STT (no API key, $0 cost)
uv run bustt-axi path/to/memo.mp4 --backend local --out transcripts --format json+txt
```

## Local Speech-to-Text Configuration
`bustt-axi` supports self-hosted OpenAI-compatible `/v1/audio/transcriptions` endpoints via flags, environment variables, or `~/.config/bustt-axi/config.json` (precedence: flags > env > config > defaults).

If the new default file is absent, the CLI reads `~/.config/butts/config.json`. Use `--config` or `BUTTS_CONFIG` to select an explicit file.

The `--backend local` preset defaults to `http://127.0.0.1:8080/v1` (model `tdt-0.6b-v3-f16`, no API key, `verbose_json` with single unlabelled speaker `SPEAKER_0`, chunk limits `15 MiB` / `90 s`, and `$0.00/min` pricing metadata). To point `--backend local` at a remote or self-hosted server, set `base_url` in `~/.config/bustt-axi/config.json`, or override it with `BUTTS_BASE_URL` (or `OPENAI_API_BASE`) or `--base-url`. Transcribe with the default local endpoint:

```bash
uv run bustt-axi recording.webm --backend local --out transcripts
```

Ambient `OPENAI_API_KEY` is only sent to `api.openai.com`. For a secured local endpoint, pass an explicit key with `--api-key` or `BUTTS_API_KEY`, or configure `api_key` together with the non-OpenAI `backend` / `base_url` in the config file.

For a custom endpoint or a future local speaker-labelling endpoint that supports `diarized_json`:

```bash
uv run bustt-axi recording.webm \
  --base-url http://127.0.0.1:8081/v1 \
  --model my-diarizer-model \
  --diarize
```

Optional `~/.config/bustt-axi/config.json` (or `--config <path>` / `BUTTS_CONFIG`):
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

## AXI output

Bare `bustt-axi` shows backend status, five recent JSON or TXT transcript
files from `./transcripts`, and up to five recent session summaries captured
by the opt-in hooks. Use `bustt-axi --full` for the complete transcript list.
Transcription and remapping emit per-input rows with `input`, `written`,
`skipped`, and `segments`, plus aggregate counts. Use `--fields speakers`
for either operation, or `--fields speakers,duration_seconds,chunks` for
transcription. A wholly skipped input has a null segment count because it was
not processed. Pass `--skip-existing` to reuse existing outputs without calling
the backend for a wholly skipped input, or `--overwrite` to replace them.

Speaker inspection previews up to 500 characters per speaker per chunk and
reports the original character count when clipped. Use `--inspect-speakers
--full` to see complete text. Transcript files retain their JSON or TXT schema.
Errors include `error`, `exit_code`, and `help[]`. Each command has `--help`
with examples. Use `-v`, `-V`, or `--version` alone for a bare version string.

## Agent discovery

From the workspace where you want ambient transcript context, opt in for your
agent:

```bash
bustt-axi setup hooks --agent claude
bustt-axi setup hooks --agent codex
bustt-axi setup hooks --agent opencode
```

Each command manages one local integration in `.claude/settings.json`,
`.codex/hooks.json`, or `.opencode/plugins/bustt-axi.js` (OpenCode 1.x).
Use `--dry-run` to preview, `--status` to inspect, and `--uninstall` to remove
it. Rerun setup after moving the executable to repair its path. In Codex, trust
the project and approve the hook in `/hooks`. If hooks are disabled, set
`hooks = true` under `[features]` in Codex configuration.

At session start, the integration shows the local home view with workspace
transcript metadata and up to five recent session summaries. At session end,
Claude Code and Codex call `bustt-axi context end` with their hook payload.
OpenCode summarizes recent shell calls when the session goes idle or is deleted.
Rerun setup to add capture to a workspace configured with an older version.

Capture reads up to the last 4 MiB of the agent transcript locally and counts
recognized shell invocations by operation (transcription, speaker inspection,
or speaker remapping). Recognition is static and best effort: it does not count
invocations behind shell keywords, loops, `time`, `nohup`, `command`, `exec`,
`find -exec`, `xargs`, or `$(...)`; scripts whose quoting cannot be parsed are
skipped rather than guessed. The OpenCode plugin tracks up to 32 candidate
commands per session for up to 16 sessions in memory. Capture makes no network
calls. The local database stores only counts, timestamps, and hashed workspace
and session identifiers. It keeps the latest 50 summaries across workspaces.
Command arguments and transcript text are never stored in the database.

Use `bustt-axi context` to view recent summaries for the current workspace.
Both this command and the home view report `recent_sessions: 0` when there
are no summaries. If the history cannot be read, they report
`recent_sessions_warning` and still return successfully.
Uninstall stops capture. To clear saved history across all workspaces, delete
`$XDG_STATE_HOME/bustt-axi/sessions.sqlite3` (default location
`~/.local/state/bustt-axi/sessions.sqlite3`).

For on-demand discovery, install the bundled Agent Skill instead:

```bash
npx skills add ddbaron/bustt-axi --skill bustt-axi
```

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
uv run bustt-axi transcripts/meeting.json --inspect-speakers
uv run bustt-axi transcripts/meeting.json \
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
uv run python scripts/generate_skill.py --check
uv run pytest
uv build
```

## Project Structure
- `src/butts_cli/cli.py` – CLI parsing, fast `--version` path, AXI dispatch and error handling.
- `src/butts_cli/axi.py` – AXI home, help, doctor, and result summary documents.
- `src/butts_cli/hooks.py` – Opt-in workspace session hooks for Claude, Codex, and OpenCode.
- `src/butts_cli/invocations.py` – Shell command recognition and Codex exec literal extraction.
- `src/butts_cli/sessionlog.py` – Local session-end capture and workspace-scoped summaries.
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
- `scripts/generate_skill.py` – Generates and checks the committed agent skill against the home view help.
- `tests/` – Offline pytest suite.

## License
This project is licensed under the [MIT License](LICENSE). Feel free to fork, modify, and distribute per the license terms.
