---
name: butts
description: >
  Transcribe audio or video recordings into speaker-diarized or local STT JSON/TXT transcripts
  using the butts CLI, inspect speaker labels by chunk, and remap speakers offline.
---

# butts

`butts` is an AXI-compliant CLI for transcribing `.webm`, `.mp4`, `.mp3`, `.m4a`, and `.wav` files.
All structured output and errors are emitted as TOON on stdout; verbose progress goes to stderr.

## Commands

- Check local backend config, credentials, and ffmpeg without network calls:
  ```sh
  butts doctor
  butts doctor --backend local
  ```
- Transcribe with OpenAI diarization (default, requires `OPENAI_API_KEY`):
  ```sh
  butts <file.webm> --out transcripts --format json+txt
  ```
- Transcribe with local self-hosted STT (no API key, $0 cost, 15 MiB / 90 s chunks, `SPEAKER_0`):
  ```sh
  butts <file.webm> --backend local --out transcripts --format json+txt
  ```
- Transcribe against a custom or future local diarizing endpoint:
  ```sh
  butts <file.webm> --base-url <url> --model <model> --diarize
  ```
- Inspect speaker labels by chunk in an existing JSON transcript:
  ```sh
  butts <transcript.json> --inspect-speakers
  ```
- Remap speaker labels offline without an API call:
  ```sh
  butts <transcript.json> --remap-only --speaker-map <map.json> --out transcripts/remapped --format json+txt --overwrite
  ```
- Full flags, defaults, and environment variables:
  ```sh
  butts --help
  ```
