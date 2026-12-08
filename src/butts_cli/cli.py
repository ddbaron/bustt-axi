"""Command-line interface and AXI entry point for bustt-axi."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from . import __version__

if TYPE_CHECKING:
    import argparse

    from .models import BackendConfig

_VERSION_FLAGS = ("--version", "-v", "-V")


def _try_version_fast_path(argv: Sequence[str]) -> bool:
    """Handle bare --version / -v / -V before importing heavy modules."""

    if len(argv) == 1 and argv[0] in _VERSION_FLAGS:
        sys.stdout.buffer.write(f"{__version__}\n".encode())
        sys.stdout.buffer.flush()
        return True
    return False


def build_parser(command: str = "") -> argparse.ArgumentParser:
    """Create the argument parser with AXI-compliant error handling."""

    import argparse

    from .models import PROG, usage_error

    class _AxiArgumentParser(argparse.ArgumentParser):
        flags: list[str]

        def error(self, message: str) -> None:
            raise usage_error(
                message,
                "Valid flags: " + ", ".join(self.flags),
            )

    prog = f"{PROG} {command}" if command else PROG
    parser = _AxiArgumentParser(prog=prog, add_help=False, allow_abbrev=False)

    def add(*flags: str, **kwargs: object) -> None:
        action = parser.add_argument(*flags, **kwargs)
        parser.flags.extend(action.option_strings)

    parser.flags = []
    add("-h", "--help", action="store_true", dest="show_help")
    if command == "setup hooks":
        add("--agent", choices=("claude", "codex", "opencode"), required=True)
        operations = parser.add_mutually_exclusive_group()
        for flag in ("--status", "--dry-run", "--uninstall"):
            operations.add_argument(flag, action="store_true")
            parser.flags.append(flag)
        return parser

    if command == "context":
        parser.add_argument("operation", choices=("end",), nargs="?")
        return parser

    if command not in ("--inspect-speakers", "--remap-only"):
        add("--backend", choices=("openai", "local"))
        add("--base-url")
        add("--model")
        add("--api-key", "--api-k")
        add("--diarize", action=argparse.BooleanOptionalAction)
        add("--config", "--conf", type=Path)
        add("--max-chunk-mb", type=int)
        add("--max-chunk-seconds", "--max-chunk-sec", type=float)
        add("--large-file-strategy", choices=("quality", "fast", "legacy"), default="quality")
    if command == "doctor":
        return parser

    parser.add_argument("inputs", nargs="*", type=Path)
    if not command:
        add("-v", "-V", "--version", action="store_true", dest="show_version")
        add("--chunking", "--chunk", choices=("auto", "none"))
        add("--preprocess-audio", "--preprocess", choices=("auto", "always", "never"))
        add("--apply-speaker-map", action="store_true")
    if command != "--inspect-speakers":
        add("-o", "--out", type=Path, default=Path("transcripts"))
        add("--format", choices=("json", "txt", "json+txt"), default="json")
        add("--speaker-map", type=Path)
        add("--overwrite", action="store_true")
        add("--skip-existing", action="store_true")
        add("--verbose", action="store_true")
        add("--fields")
        add("--remap-only", action="store_true")
    if command != "--remap-only":
        add("--full", action="store_true")
        add("--inspect-speakers", action="store_true")
    return parser


def _apply_large_file_strategy(args: argparse.Namespace) -> None:
    if args.large_file_strategy == "legacy" and args.preprocess_audio is None:
        args.preprocess_audio = "never"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    _apply_large_file_strategy(args)
    if args.preprocess_audio is None:
        args.preprocess_audio = "auto"
    if args.chunking is None:
        args.chunking = "auto"
    return args


def _validate_flags(args: argparse.Namespace) -> None:
    from .axi import REMAP_FIELDS, TRANSCRIBE_FIELDS
    from .models import PROG, usage_error

    if args.full and not args.inspect_speakers:
        raise usage_error(
            "--full is available for home and speaker inspection.",
            f"Run `{PROG} --full` or `{PROG} --inspect-speakers --full -- <transcript.json>`.",
        )
    available = (
        () if args.inspect_speakers else (REMAP_FIELDS if args.remap_only else TRANSCRIBE_FIELDS)
    )
    fields = [] if args.fields is None else [part.strip() for part in args.fields.split(",")]
    if any(field not in available for field in fields):
        hint = (
            f"Use `--fields {','.join(available)}` or request a subset."
            if available
            else "Remove --fields when inspecting speakers."
        )
        raise usage_error("Unsupported --fields selection for this mode.", hint)
    args.fields = tuple(dict.fromkeys(fields))

    if not args.inputs:
        raise usage_error(
            "At least one input file is required.",
            f"Usage: `{PROG} <file.webm> --out transcripts` or run `{PROG} --help`.",
        )

    if args.overwrite and args.skip_existing:
        raise usage_error(
            "Cannot use --overwrite and --skip-existing together.",
            "Choose either `--overwrite` or `--skip-existing`.",
        )

    if args.apply_speaker_map and not args.speaker_map:
        raise usage_error(
            "--apply-speaker-map requires --speaker-map <file>.",
            f"Pass `--speaker-map <map.json> --apply-speaker-map` to `{PROG}`.",
        )

    if args.remap_only and not args.speaker_map:
        raise usage_error(
            "--remap-only requires --speaker-map <file>.",
            f"Usage: `{PROG} <transcript.json> --remap-only --speaker-map <map.json>`.",
        )

    if args.remap_only and args.inspect_speakers:
        raise usage_error(
            "Cannot use --remap-only and --inspect-speakers together.",
            "Run `--inspect-speakers` first, then `--remap-only --speaker-map <map.json>`.",
        )


def _validate_input_files(files: Sequence[Path]) -> None:
    from .models import ALLOWED_EXTENSIONS, failure

    for path in files:
        if not path.exists():
            raise failure(f"Input file not found: {path}", "Verify the file path and rerun.")
        if not path.is_file():
            raise failure(
                f"Input path is not a file: {path}",
                "Pass one or more audio/video files, not directories.",
            )
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            raise failure(
                f"Unsupported file extension for {path.name}. Allowed: {allowed}.",
                f"Pass a file with one of: {allowed}.",
            )


def _validate_transcript_files(files: Sequence[Path]) -> None:
    from .models import failure

    for path in files:
        if not path.exists():
            raise failure(
                f"Input transcript not found: {path}",
                "Verify the transcript JSON path and rerun.",
            )
        if not path.is_file():
            raise failure(
                f"Input transcript path is not a file: {path}",
                "Pass one or more .json transcript files.",
            )
        if path.suffix.lower() != ".json":
            raise failure(
                f"Unsupported transcript extension for {path.name}. Allowed: .json.",
                "Pass a .json transcript file generated by bustt-axi.",
            )


def _resolve_backend_for_args(args: argparse.Namespace) -> BackendConfig:
    from . import config

    return config.resolve_backend_config(
        backend=args.backend,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        diarize=args.diarize,
        max_chunk_mb=args.max_chunk_mb,
        max_chunk_seconds=args.max_chunk_seconds,
        large_file_strategy=args.large_file_strategy,
        config_path=args.config,
    )


def _execute(raw_argv: Sequence[str], secrets: tuple[str, ...]) -> None:
    import time

    from . import axi, config, output
    from .models import PROG, usage_error
    from .speakers import inspect_transcript_speakers, load_speaker_map, speaker_map_entry_count
    from .transcript import remap_existing_transcripts

    started_at = time.perf_counter()

    if not raw_argv or list(raw_argv) == ["--full"]:
        backend_cfg = config.resolve_backend_config()
        output.write_document(axi.home_document(backend_cfg, full=bool(raw_argv)), secrets=secrets)
        return

    command = raw_argv[0]
    rest = list(raw_argv[1:])
    options = rest[: rest.index("--")] if "--" in rest else rest
    wants_help = command != "--" and ("-h" in options or "--help" in options)
    if command == "doctor":
        doc = (
            axi.doctor_help_document()
            if wants_help
            else axi.doctor_document(
                _resolve_backend_for_args(build_parser("doctor").parse_args(rest))
            )
        )
        output.write_document(doc, secrets=secrets)
        return

    if command == "context":
        from .sessionlog import capture_session, recent_sessions

        if wants_help:
            output.write_document(axi.context_help_document(), secrets=secrets)
        elif build_parser("context").parse_args(rest).operation == "end":
            if not sys.stdin.isatty():
                capture_session(sys.stdin.buffer, Path.cwd())
        else:
            sessions = recent_sessions(Path.cwd())
            doc = {"recent_sessions": sessions, "help": [f"{PROG} context --help", PROG]}
            output.write_document(doc, secrets=secrets)
        return

    if command == "setup":
        from .hooks import hooks_help_document, setup_hooks

        if wants_help:
            doc = hooks_help_document()
        elif rest and rest[0] == "hooks":
            doc = setup_hooks(build_parser("setup hooks").parse_args(rest[1:]))
        else:
            raise usage_error(
                "Expected the setup subcommand hooks.", f"Run `{PROG} setup hooks --help`."
            )
        output.write_document(doc, secrets=secrets)
        return

    if wants_help or command in {"-h", "--help"}:
        output.write_document(axi.help_document(), secrets=secrets)
        return

    operands = [command, *options] if command != "--" else []
    modes = {"--remap-only", "--inspect-speakers"}.intersection(operands)
    if len(modes) == 1:
        build_parser(modes.pop()).parse_args(raw_argv)
    args = parse_args(raw_argv)

    if args.show_version:
        if len(raw_argv) > 1:
            raise usage_error(
                "--version takes no further arguments.",
                f"Run `{PROG} --version` on its own, or `{PROG} --help`.",
            )
        output.write_version(__version__)
        return

    _validate_flags(args)

    if args.remap_only or args.inspect_speakers:
        _validate_transcript_files(args.inputs)
    else:
        backend_cfg = _resolve_backend_for_args(args)
        _validate_input_files(args.inputs)

    speaker_map = None
    if args.speaker_map:
        speaker_map = load_speaker_map(args.speaker_map)
        count = speaker_map_entry_count(speaker_map)
        suffix = "entry" if count == 1 else "entries"
        output.log_verbose(args.verbose, f"[bustt-axi] Loaded speaker map with {count} {suffix}.")

    if args.inspect_speakers:
        inspections = inspect_transcript_speakers(args.inputs, full=args.full, secrets=secrets)
        output.write_document(
            axi.inspect_speakers_document(inspections, full=args.full), secrets=secrets
        )
        return

    if args.remap_only:
        assert speaker_map is not None
        results = remap_existing_transcripts(
            args.inputs,
            args.out,
            args.format,
            speaker_map,
            overwrite=args.overwrite,
            skip_existing=args.skip_existing,
            verbose=args.verbose,
        )
        doc = axi.summarize_outputs({"status": "ok", "mode": "remap"}, results, args.fields)
        output.write_document(doc, secrets=secrets)
        return

    from .pipeline import run_transcription

    summary = run_transcription(
        inputs=args.inputs,
        out_dir=args.out,
        output_format=args.format,
        chunking=args.chunking,
        preprocess_audio=args.preprocess_audio,
        large_file_strategy=args.large_file_strategy,
        backend_cfg=backend_cfg,
        speaker_map=speaker_map,
        apply_speaker_map=args.apply_speaker_map,
        overwrite=args.overwrite,
        skip_existing=args.skip_existing,
        verbose=args.verbose,
        started_at=started_at,
    )
    files = summary["files"]
    assert isinstance(files, list)
    output.write_document(axi.summarize_outputs(summary, files, args.fields), secrets=secrets)


def _secret_inputs(raw_argv: Sequence[str]) -> tuple[str | None, Path | None]:
    # Collect redaction inputs independently of validation so errors involving
    # another option cannot expose the explicit key.
    found: dict[str, str] = {}
    names = {"--api-key": "api_key", "--api-k": "api_key", "--config": "config", "--conf": "config"}
    for i, arg in enumerate(raw_argv):
        if arg == "--":
            break
        flag, equals, value = arg.partition("=")
        if flag in names:
            following = raw_argv[i + 1] if i + 1 < len(raw_argv) else ""
            found[names[flag]] = value if equals else following
    config = found.get("config")
    return found.get("api_key"), Path(config) if config else None


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the CLI."""

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if _try_version_fast_path(raw_argv):
        return 0

    from . import config, output
    from .models import PROG, CliError, ExitCode

    api_key_flag, config_flag = _secret_inputs(raw_argv)
    secrets = config.effective_secrets(api_key=api_key_flag, config_path=config_flag)
    try:
        _execute(raw_argv, secrets)
        return int(ExitCode.OK)
    except CliError as error:
        return output.write_error(error, secrets=secrets)
    except OSError as exc:
        failed = CliError(
            ExitCode.FAILURE,
            f"Filesystem operation failed: {exc}",
            "Check the path and its permissions, then retry.",
        )
        return output.write_error(failed, secrets=secrets)
    except Exception as exc:
        internal = CliError(
            ExitCode.FAILURE,
            f"Unexpected error while running {PROG}: {exc}",
            "Rerun with `--verbose` to see diagnostic details on stderr.",
        )
        return output.write_error(internal, secrets=secrets)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
