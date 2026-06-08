# AGENT REFERENCE FOR THE `butts` REPOSITORY

This document orients any agentic contributor who touches this repo. It captures how to build, run, and extend the diarizing CLI while preserving the project’s conventions. There are currently **no Cursor/Copilot rule files** in the tree, so the guidance below is the canonical source.

## 1. PROJECT SNAPSHOT
- **Purpose:** `butts` is a Python CLI that chunks `.webm` (and similar) audio/video, calls OpenAI’s `gpt-4o-transcribe-diarize`, and emits diarized transcripts (JSON and/or TXT).
- **Structure:**
  - `src/butts_cli/cli.py` – the entire CLI implementation.
  - `pyproject.toml` – Hatch/uv metadata; script entry point `butts_cli.cli:main`.
  - `spec.md` – feature specification + known limitations (25 MB upload limit, diarization quality caveats).
  - `plan.md` – implementation checklist (items 1‑8 done; step 9 remains for future tests).
  - `samples/` and `transcripts/` – ad hoc artifacts (gitignored outputs belong under `transcripts/`).

## 2. ENVIRONMENT & DEPENDENCIES
- **Python:** target 3.11+; repo pins `requires-python = ">=3.10"` but the maintained virtualenv uses 3.11 via `uv`.
- **Virtualenv creation:**
  ```bash
  uv venv .venv
  ```
- **Install project + deps (editable):**
  ```bash
  uv pip install --python .venv/bin/python -e .
  ```
- **Activation (if needed):** `source .venv/bin/activate`. Prefer `uv run …` for one-off commands.
- **Core runtime deps:** `requests>=2.32.3`, plus **system-level ffmpeg/ffprobe** for chunking.
- **Secrets:** `OPENAI_API_KEY` **must** be present in the environment; no other secrets are stored locally.

## 3. BUILD / LINT / TEST COMMANDS
- **Build wheel/sdist (checks packaging):**
  ```bash
  uv build
  ```
- **Install linting tools (optional but encouraged):**
  ```bash
  uv pip install --python .venv/bin/python ruff
  ```
- **Lint all Python (no repo config; relies on Ruff defaults):**
  ```bash
  uv run ruff check src
  ```
- **Format (if you adopt Ruff formatter):**
  ```bash
  uv run ruff format src
  ```
- **Tests:** no automated suite yet (plan.md step 9). When tests arrive, standardize on Pytest:
  ```bash
  uv run pytest                 # full suite (future)
  uv run pytest tests/test_cli.py::test_some_case   # single test example
  ```
  _Until tests exist, rely on manual CLI runs (see below)._ 
- **Type checking (optional for larger changes):**
  ```bash
  uv pip install --python .venv/bin/python mypy
  uv run mypy src/butts_cli
  ```

## 4. RUNNING THE CLI (VERIFICATION / DEMOS)
- **Basic help:** `uv run butts --help`
- **Typical invocation (auto-chunk, JSON+TXT outputs):**
```bash
uv run butts path/to/file.webm --out transcripts --format json+txt --overwrite --verbose
```
- **Large (>25 MB) files:** leave `--chunking auto` (the default). The tool chunks to ≈24 MB segments with 1.5 s overlaps before calling OpenAI.
- **Speaker naming:** provide a JSON map and apply it immediately:
```bash
uv run butts recording.webm --speaker-map speaker_map.json --apply-speaker-map
```
- **Manual regression clip:** `samples/manual-test.webm` + its output in `transcripts/manual-test.json` demonstrates expected diarized JSON.

## 5. CODE STYLE & DESIGN GUIDELINES
### Imports & modules
- Always include `from __future__ import annotations` in new modules.
- Standard library first, blank line, third-party libs (only `requests` currently). Keep alphabetized blocks.
- Prefer `pathlib.Path` over `os.path`; avoid manual string path building.

### Typing & structure
- Use type hints everywhere (functions, dataclasses, complex literals). Use `typing.Sequence`, `Dict`, `List` as in `cli.py`.
- Data records (chunks, segments, transcripts) should use `@dataclass` for clarity.
- Keep helper functions “pure” where possible (no hidden state); pass `verbose`, `speaker_map`, etc. explicitly.

### Formatting
- Default to Black/Ruff-compatible formatting (99% already in Black style). 4‑space indents, hanging indents for multi-line structures.
- One top-level blank line between functions; docstrings for any helper that’s non-trivial.

### CLI & error handling
- Use `argparse` for any new CLI flags; convert file inputs to `Path` immediately.
- Enforce option invariants in `_validate_flags` to fail fast with `SystemExit`.
- When interacting with the API or filesystem, raise `SystemExit` with actionable, user-friendly text (mirroring `cli.py`).
- Wrap subprocess calls through `_run_subprocess` to centralize ffmpeg/ffprobe error reporting.

### Logging
- All human-facing progress logs should go through `_log(verbose, message)`; never use bare `print` outside that helper.
- Include file names/chunk indices in verbose logs for traceability, as demonstrated in `_transcribe_chunk` and `_chunk_file`.

### Networking & retries
- One HTTP client (`requests.post`) lives inside `_transcribe_chunk`. If you add more calls, reuse the same pattern: `max_attempts`, exponential backoff, retry on {429, 500, 502, 503, 504}.
- Never store API responses raw; parse JSON immediately and validate structure (see `_parse_segments`).

### Naming conventions
- Functions: `snake_case`; classes/dataclasses: `PascalCase`; constants: `UPPER_SNAKE`.
- Stick to descriptive helper names (`_prepare_chunks`, `_apply_speaker_map_to_segments`) and keep file-private functions prefixed with `_`.

### External tools & side effects
- Assume ffmpeg/ffprobe are available on `$PATH`. When adding tooling, enforce presence with friendly errors similar to `_run_subprocess`.
- Temporary files go under `tempfile.mkdtemp(prefix="butts_chunks_")` and must be cleaned in `finally` blocks (see `ChunkPlan.cleanup`).

## 6. CONTRIBUTION WORKFLOW
- Prefer `uv` over `pip`/`pipx` (repo owners requested this). When documenting steps or scripts, use `uv` commands.
- Follow the implementation checklist in `plan.md`; if you add new phases, extend that file.
- Manual verification is still required (until automated tests land). Record any new sample clips in `samples/` and keep outputs in `transcripts/` (already gitignored).
- Do **not** commit secrets or large media; `.webm` fixtures should remain lightweight.

## 7. KNOWN LIMITATIONS & MANUAL CHECKS
- **25 MB API upload limit:** handled by chunking, but (a) a single chunk can still exceed the limit if you override `--max-chunk-mb`, and (b) ffmpeg must exist locally.
- **Audio quality impacts diarization:** noisy/overlapping speech can produce inaccurate speaker labels. Document any audio-cleanup steps in PR descriptions.
- **No automated test suite yet:** after meaningful changes, run:
  ```bash
  uv run butts samples/manual-test.webm --chunking none --out transcripts --overwrite --verbose
  ```
  Inspect `transcripts/manual-test.json` to ensure diarized structure remains sane.
- **API cost awareness:** `_write_json_output` estimates price at $0.006/min; update this constant if OpenAI pricing changes.

## 8. EXTENDING THE TOOLING
- If you add new outputs (SRT/VTT, etc.), mirror existing helpers: parse once, format in dedicated functions, respect `--format` semantics.
- Future tests should target chunk merging, speaker-map application, and CLI flag validation. Keep them fast (no real network); leverage patching like current manual verifications.
- Any new dependencies must be added to `pyproject.toml` and installed via `uv pip install --python .venv/bin/python <dep>` to keep lockstep.

Stay within these guidelines and every agentic contributor will have a consistent, low-friction experience. Happy hacking!
