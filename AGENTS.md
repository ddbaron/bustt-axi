# AGENT REFERENCE FOR THE `bustt-axi` REPOSITORY

This document orients any agentic contributor who touches this repo. It captures how to build, run, and extend the diarizing CLI while preserving the project’s conventions. There are currently **no Cursor/Copilot rule files** in the tree, so the guidance below is the canonical source.

## 1. PROJECT SNAPSHOT
- **Purpose:** `bustt-axi` is an AXI-compliant Python CLI that preprocesses large/video inputs into compact audio, chunks upload-sized or overlong audio/video as needed, caches completed chunk transcriptions, calls OpenAI’s `gpt-4o-transcribe-diarize` or a configurable local OpenAI-compatible STT endpoint, and emits transcripts (JSON and/or TXT) with TOON summaries on stdout.
- **Structure:**
  - `src/butts_cli/` – modular CLI implementation (`cli.py`, `axi.py`, `hooks.py`, `backend.py`, `cache.py`, `config.py`, `media.py`, `models.py`, `output.py`, `pipeline.py`, `speakers.py`, `transcript.py`).
  - `pyproject.toml` – Hatch/uv metadata; script entry point `butts_cli.cli:main`.
  - `scripts/check_file_size.py` – per-file LOC guard (warn > 500, error >= 1000).
  - `scripts/generate_skill.py` – regenerates and checks `.agents/skills/bustt-axi/SKILL.md` from the home view help.
  - `tests/` – offline pytest suite.
  - `transcripts/` – ad hoc, gitignored output artifacts.

## 2. ENVIRONMENT & DEPENDENCIES
- **Python:** target 3.11+; repo pins `requires-python = ">=3.10"` but the maintained virtualenv uses 3.11 via `uv`.
- **Create/install the environment (project + dev deps, editable):**
  ```bash
  uv sync
  ```
- **Activation (if needed):** `source .venv/bin/activate`. Prefer `uv run …` for one-off commands.
- **Core runtime deps:** `requests>=2.33.0`, its security floors pinned directly (`certifi>=2026.10.18`, `idna>=3.15`, `urllib3>=2.8.0`), and `toon-format>=1.2,<2`, plus **system-level ffmpeg/ffprobe** for audio preprocessing and chunking.
- **Secrets:** `OPENAI_API_KEY` is required for the default OpenAI backend and is never sent to non-OpenAI endpoints. Local/custom endpoints accept an explicit `--api-key` or `BUTTS_API_KEY`; the local preset defaults to `http://127.0.0.1:8080/v1` and is overridable with `--base-url`, `BUTTS_BASE_URL`/`OPENAI_API_BASE`, or config.

## 3. BUILD / LINT / TEST COMMANDS
- **Build wheel/sdist (checks packaging):**
  ```bash
  uv build
  ```
- **Lint all Python:**
  ```bash
  uv run ruff check src tests scripts
  python3 scripts/check_file_size.py
  ```
- **Format (if you adopt Ruff formatter):**
  ```bash
  uv run ruff format src tests scripts
  ```
- **Tests:** offline Pytest suite under `tests/`:
  ```bash
  uv run pytest
  uv run pytest tests/test_cli_and_axi.py::test_version_flags_print_bare_version
  ```
- **Type checking (optional for larger changes):**
  ```bash
  uv pip install --python .venv/bin/python mypy
  uv run mypy src/butts_cli
  ```

## 4. RUNNING THE CLI (VERIFICATION / DEMOS)
- **Basic help:** `uv run bustt-axi --help`
- **Typical invocation (auto-chunk, JSON+TXT outputs):**
```bash
uv run bustt-axi path/to/file.webm --out transcripts --format json+txt --overwrite --verbose
```
- **Large/video files:** leave `--preprocess-audio auto` and `--chunking auto` (the defaults). The tool first extracts compact mono Opus audio for video inputs or files over `--max-chunk-mb`, then chunks by both upload size (`--max-chunk-mb`) and duration (`--max-chunk-seconds`) with 1.5 s overlaps before calling the configured backend. Default limits are 24 MiB / 1200 s for OpenAI and 15 MiB / 90 s for the local preset. Completed chunks are cached under `transcripts/.butts-cache/` and reused on rerun when the source fingerprint and backend/preprocessing/chunking settings still match.
- **Legacy original-media uploads:** use `--preprocess-audio never` only when you need to chunk/upload the original media stream instead of extracted audio.
- **Speaker naming:** provide a JSON map and apply it immediately:
```bash
uv run bustt-axi recording.webm --speaker-map speaker_map.json --apply-speaker-map
```
- **Remap existing transcripts:** repair speaker names without another OpenAI request:
```bash
uv run bustt-axi transcripts/recording.json --remap-only --speaker-map speaker_map.json --out transcripts/remapped --format json+txt --overwrite
```
- **Inspect speaker labels:** summarize chunk-local labels and snippets before building a speaker map:
```bash
uv run bustt-axi transcripts/recording.json --inspect-speakers
```
- **Large-file presets:** use `--large-file-strategy quality|fast|legacy` for default quality behavior, request chunks capped at the backend preset limit (600 s for OpenAI, 90 s for local), or original-media preprocessing behavior. Explicit `--preprocess-audio`, `--chunking`, and `--max-chunk-seconds` flags override the preset.

## 5. CODE STYLE & DESIGN GUIDELINES
### Imports & modules
- Always include `from __future__ import annotations` in new modules.
- Standard library first, blank line, third-party libs (`requests`, `toon_format`). Keep alphabetized blocks.
- Prefer `pathlib.Path` over `os.path`; avoid manual string path building.

### Typing & structure
- Use type hints everywhere (functions, dataclasses, complex literals) with built-in generics (`list`, `dict`) and `collections.abc.Sequence`.
- Data records (chunks, segments, transcripts) should use `@dataclass` for clarity.
- Keep helper functions “pure” where possible (no hidden state); pass `verbose`, `speaker_map`, etc. explicitly.

### Formatting
- Default to Black/Ruff-compatible formatting (99% already in Black style). 4‑space indents, hanging indents for multi-line structures.
- One top-level blank line between functions; docstrings for any helper that’s non-trivial.

### CLI & error handling
- Use `argparse` for any new CLI flags; convert file inputs to `Path` immediately.
- Enforce flag invariants in `_validate_flags` and config/limit invariants in `config.resolve_backend_config`; both fail fast with `CliError` (`ExitCode.USAGE`).
- When interacting with the API or filesystem, raise `CliError` (`ExitCode.FAILURE`) with actionable, user-friendly text rendered as TOON on stdout.
- Wrap subprocess calls through `run_subprocess` to centralize ffmpeg/ffprobe error reporting.

### Logging
- All human-facing progress logs should go through `log_verbose(verbose, message)` (written to stderr so stdout stays pure TOON); never use bare `print` outside `output.py`.
- Include file names/chunk indices in verbose logs for traceability, as demonstrated in `OpenAICompatibleBackend.transcribe` and `chunk_file`.
- Keep progress logs flushed on stderr so long requests do not look stalled. Use `output.write_document` for structured stdout output.

### Networking & retries
- One HTTP client (`requests.post`) lives inside `OpenAICompatibleBackend.transcribe`. If you add more calls, reuse the same pattern: `max_attempts`, exponential backoff, retry on {429, 500, 502, 503, 504}.
- Never store API responses raw; parse JSON immediately and validate structure (see `parse_segments`).
- Chunk caches must store normalized segments plus invalidation metadata only, never raw API response bodies. Keep cache metadata in sync with source fingerprint, model, preprocessing settings, chunk settings, and chunk metadata.

### Naming conventions
- Functions: `snake_case`; classes/dataclasses: `PascalCase`; constants: `UPPER_SNAKE`.
- Stick to descriptive helper names (`prepare_chunks`, `apply_speaker_map_to_segments`) and keep file-private functions prefixed with `_`.
- Speaker maps support three layers: `global`, `chunks`, and `windows`. Time-window mappings override chunk mappings, and chunk mappings override global mappings. Preserve `raw_speaker` and `chunk_index` in JSON whenever speaker labels are applied.

### External tools & side effects
- Assume ffmpeg/ffprobe are available on `$PATH`. When adding tooling, enforce presence with friendly errors similar to `run_subprocess`.
- Temporary files go under `tempfile.mkdtemp(prefix="butts_audio_")` for preprocessed audio or `tempfile.mkdtemp(prefix="butts_chunks_")` for chunk-only runs and must be cleaned in `finally` blocks (see `ChunkPlan.cleanup`).
- Chunk caches go under `transcripts/.butts-cache/<source-hash>/chunk-000.json`, are gitignored, and should be written immediately after each successful chunk transcription.

## 6. CONTRIBUTION WORKFLOW
- Prefer `uv` over `pip`/`pipx` (repo owners requested this). When documenting steps or scripts, use `uv` commands.
- Keep generated outputs under `transcripts/` (already gitignored).
- Do **not** commit secrets or large media; `.webm` fixtures should remain lightweight.

## 7. KNOWN LIMITATIONS & MANUAL CHECKS
- **25 MB API upload limit:** handled by audio preprocessing plus size-aware chunking, but very low `--max-chunk-mb` values may be impossible for high-bitrate media.
- **Model duration limit:** handled by `--max-chunk-seconds` when `--chunking auto` is enabled; `--chunking none` intentionally bypasses local chunk planning.
- **Chunk cache:** cache entries are reused only when invalidation metadata matches; `--overwrite` bypasses and refreshes cache entries.
- **Speaker reconciliation:** global speaker maps work for stable labels; per-chunk and time-window maps are available when diarization labels change across chunks or within a transcript. `--remap-only` can repair existing JSON outputs without re-transcribing.
- **Diagnostics:** `--inspect-speakers` reads existing JSON outputs without requiring `OPENAI_API_KEY` and summarizes labels by `chunk_index`. Verbose transcription runs report chunk elapsed time, cache/API counts, estimated cost, and total elapsed time.
- **Audio quality impacts diarization:** noisy/overlapping speech can produce inaccurate speaker labels. Document any audio-cleanup steps in PR descriptions.
- **Automated checks:** run `uv run pytest`, `uv run ruff check src tests scripts`, `python3 scripts/check_file_size.py`, and `uv run python scripts/generate_skill.py --check` after meaningful changes.
- **API cost awareness:** `OPENAI_RATE_PER_MINUTE_USD` estimates OpenAI price at $0.006/min (local/non-OpenAI endpoints default to $0.00/min); update this constant if OpenAI pricing changes.

## 8. EXTENDING THE TOOLING
- If you add new outputs (SRT/VTT, etc.), mirror existing helpers: parse once, format in dedicated functions, respect `--format` semantics.
- Tests cover chunk merging, rich speaker-map application, remap-only behavior, speaker inspection, strategy preset behavior, and CLI flag validation. Keep new tests fast (no real network), mocking only HTTP/subprocess boundaries.
- Add new dependencies with `uv add <dep>` (or edit `pyproject.toml` and run `uv lock`), then commit the updated `uv.lock`; CI runs `uv sync --locked`.

Stay within these guidelines and every agentic contributor will have a consistent, low-friction experience. Happy hacking!
