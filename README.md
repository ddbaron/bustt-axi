# butts – Diarized Transcription CLI

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`butts` is a lightweight Python CLI that cuts large `.webm`, `.mp4` (and similar) audio/video files into upload-friendly chunks, sends each chunk to OpenAI’s `gpt-4o-transcribe-diarize` endpoint, and merges the speaker-aware transcripts back into neatly formatted JSON and/or TXT outputs.

## Features
- **Automatic chunking** of recordings that exceed the 25 MB OpenAI upload limit (ffmpeg-based, with overlap handling).
- **Speaker diarization** via `gpt-4o-transcribe-diarize`, including optional speaker-map remapping for human-friendly names.
- **Multiple output formats:** JSON (with metadata & pricing estimate) and plaintext transcripts.
- **Verbose logging** to follow chunk creation, retries, merging, and output writing.

## Requirements
- Python 3.11+ (the repo pins `requires-python >=3.10`, but tooling prefers 3.11 via `uv`).
- `uv` (https://github.com/astral-sh/uv) for environment management.
- `ffmpeg`/`ffprobe` installed and on your `$PATH`.
- An `OPENAI_API_KEY` with access to `gpt-4o-transcribe-diarize`.

## Quick Start
```bash
git clone https://github.com/<you>/butts.git
cd butts

# Setup virtual environment via uv
uv venv .venv
uv pip install --python .venv/bin/python -e .

# Run the CLI (auto-chunk, JSON output)
OPENAI_API_KEY=sk-your-key \
uv run butts path/to/video.mp4 --out transcripts --verbose
```

## Command Reference
```
usage: butts [-h] [-o OUT] [--format {json,txt,json+txt}] [--chunking {auto,none}]
             [--max-chunk-mb MAX_CHUNK_MB] [--speaker-map SPEAKER_MAP]
             [--apply-speaker-map] [--overwrite] [--skip-existing] [--verbose]
             inputs [inputs ...]
```

Common flags:
- `--chunking auto|none` – chunk large files (default `auto`).
- `--max-chunk-mb` – target chunk size (default 24 MB).
- `--speaker-map SPEAKER_MAP` + `--apply-speaker-map` – apply friendly names.
- `--format json|txt|json+txt` – choose desired output(s); defaults to JSON only.
- `--overwrite` / `--skip-existing` – control existing outputs.

## Development Workflow
```bash
# Install dev tools
uv pip install --python .venv/bin/python ruff mypy

# Lint & format
uv run ruff check src
uv run ruff format --check src

# (Future) run tests
uv run pytest
uv run pytest tests/test_cli.py::test_specific_case
```

Manual regression run (since no automated tests yet):
```bash
uv run butts samples/manual-test.webm --chunking none --out transcripts --overwrite --verbose
```
Inspect `transcripts/manual-test.json` to ensure diarized segments still look sane.

## Project Structure
- `src/butts_cli/cli.py` – all CLI logic (arg parsing, chunking, transcription, merging, output).
- `pyproject.toml` – Hatch/uv metadata and entry point (`butts_cli.cli:main`).
- `spec.md` – product requirements & known limitations.
- `plan.md` – implementation checklist (current status).
- `samples/` – small fixture clips; `transcripts/` – gitignored outputs.

## Known Limitations
- **25 MB upload limit:** The CLI autogenerates ~24 MB chunks, but misconfiguration of `--max-chunk-mb` can still exceed the API limit.
- **Diarization quality:** dependent on audio clarity; overlapping speakers or heavy noise reduce accuracy. Describe mitigation steps in PRs.
- **Cost/time:** Each chunk incurs an OpenAI request; long recordings can take several minutes and cost proportionally.

## Contributing
Contributions are welcome! Please:
1. Follow `AGENTS.md` for coding conventions (imports, logging, error handling, etc.).
2. Use `uv`-managed environments and **do not** hardcode secrets.
3. Provide sample command/output or unit tests where feasible.
4. Document notable changes in `spec.md` or `plan.md` if applicable.

## License
This project is licensed under the [MIT License](LICENSE). Feel free to fork, modify, and distribute per the license terms.
