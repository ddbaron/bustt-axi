---
name: bustt-axi
description: Transcribe audio and video, inspect speaker labels, and remap speakers offline.
---

# bustt-axi

Use an installed `bustt-axi` or run from the repository with uvx.
Replace placeholders with actual paths before running the commands.

```sh
uvx --from git+https://github.com/ddbaron/bustt-axi bustt-axi
uvx --from git+https://github.com/ddbaron/bustt-axi bustt-axi <file.webm> --out transcripts --format json+txt
uvx --from git+https://github.com/ddbaron/bustt-axi bustt-axi <transcript.json> --inspect-speakers
uvx --from git+https://github.com/ddbaron/bustt-axi bustt-axi doctor
uvx --from git+https://github.com/ddbaron/bustt-axi bustt-axi --help
```

The bare command lists backend status, recent workspace transcripts, and
session summaries. Use `--full` for the complete file list or to expand
speaker inspection previews. Read live help for backend settings and offline
remapping options. Structured results and errors use TOON on stdout. Full
transcripts are JSON or TXT files.
