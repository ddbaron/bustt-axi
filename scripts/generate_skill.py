"""Generate or check the installable discovery skill against the home view."""

from __future__ import annotations

import argparse
from pathlib import Path

from butts_cli.axi import HOME_HELP

SKILL_PATH = Path(__file__).resolve().parents[1] / ".agents/skills/bustt-axi/SKILL.md"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the committed skill")
    args = parser.parse_args()
    command = "uvx --from git+https://github.com/ddbaron/bustt-axi bustt-axi"
    examples = "\n".join(line.replace("bustt-axi", command, 1) for line in HOME_HELP)
    content = f"""---
name: bustt-axi
description: Transcribe audio and video, inspect speaker labels, and remap speakers offline.
---

# bustt-axi

Use an installed `bustt-axi` or run from the repository with uvx.
Replace placeholders with actual paths before running the commands.

```sh
{command}
{examples}
{command} --help
```

The bare command lists backend status, recent workspace transcripts, and
session summaries. Use `--full` for the complete file list or to expand
speaker inspection previews. Read live help for backend settings and offline
remapping options. Structured results and errors use TOON on stdout. Full
transcripts are JSON or TXT files.
"""
    if args.check:
        if SKILL_PATH.read_text(encoding="utf-8") != content:
            parser.exit(1, "Skill is stale. Run uv run python scripts/generate_skill.py.\n")
    else:
        SKILL_PATH.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
