---
name: bustt-axi
description: >
  Transcribe audio or video recordings into speaker-diarized or local STT JSON/TXT transcripts
  using the bustt-axi CLI, inspect speaker labels by chunk, and remap speakers offline.
---

# bustt-axi

`bustt-axi` is an AXI-compliant CLI for transcribing `.webm`, `.mp4`, `.mp3`, `.m4a`, and `.wav` files.
All structured output and errors are emitted as TOON on stdout; verbose progress goes to stderr.

## Commands

- Check local backend config, credentials, and ffmpeg without network calls:
  ```sh
  bustt-axi doctor
  bustt-axi doctor --backend local
  ```
- Transcribe with OpenAI diarization (default, requires `OPENAI_API_KEY`):
  ```sh
  bustt-axi <file.webm> --out transcripts --format json+txt
  ```
- Transcribe with local self-hosted STT (no API key, $0 cost, 15 MiB / 90 s chunks, `SPEAKER_0`). The local preset defaults to `http://127.0.0.1:8080/v1` and can be overridden with `--base-url`, `BUTTS_BASE_URL`/`OPENAI_API_BASE`, or the config file:
  ```sh
  bustt-axi <file.webm> --backend local --out transcripts --format json+txt
  ```
- Transcribe against a custom or future local diarizing endpoint:
  ```sh
  bustt-axi <file.webm> --base-url <url> --model <model> --diarize
  ```
- Ambient `OPENAI_API_KEY` is only sent to OpenAI endpoints. For a secured non-OpenAI endpoint, pass `--api-key` or `BUTTS_API_KEY` explicitly.
- Inspect speaker labels by chunk in an existing JSON transcript:
  ```sh
  bustt-axi <transcript.json> --inspect-speakers
  ```
- Remap speaker labels offline without an API call:
  ```sh
  bustt-axi <transcript.json> --remap-only --speaker-map <map.json> --out transcripts/remapped --format json+txt --overwrite
  ```
- Full flags, defaults, and environment variables:
  ```sh
  bustt-axi --help
  ```
