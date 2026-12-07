"""Command-line interface and AXI entry point for butts."""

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
_VALID_FLAGS_SUMMARY = (
    "-o/--out, --format, --backend, --base-url, --model, --api-key, "
    "--diarize/--no-diarize, --config, --chunking, --max-chunk-mb, "
    "--max-chunk-seconds, --preprocess-audio, --large-file-strategy, "
    "--speaker-map, --apply-speaker-map, --remap-only, --inspect-speakers, "
    "--overwrite, --skip-existing, --verbose, --version, --help"
)


def _try_version_fast_path(argv: Sequence[str]) -> bool:
    """Handle bare --version / -v / -V before importing heavy modules."""

    if len(argv) == 1 and argv[0] in _VERSION_FLAGS:
        sys.stdout.buffer.write(f"{__version__}\n".encode())
        sys.stdout.buffer.flush()
        return True
    return False


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with AXI-compliant error handling."""

    import argparse

    from .models import PROG, usage_error

    class _AxiArgumentParser(argparse.ArgumentParser):
        def error(self, message: str) -> None:
            raise usage_error(
                message,
                f"Valid flags: {_VALID_FLAGS_SUMMARY}. Run `{PROG} --help` for examples.",
            )

    parser = _AxiArgumentParser(prog=PROG, add_help=False)
    parser.add_argument("-h", "--help", action="store_true", dest="show_help")
    parser.add_argument("-v", "-V", "--version", action="store_true", dest="show_version")
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("-o", "--out", type=Path, default=Path("transcripts"))
    parser.add_argument("--format", choices=("json", "txt", "json+txt"), default="json")
    parser.add_argument("--backend", choices=("openai", "local"), default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--diarize", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--chunking", choices=("auto", "none"), default="auto")
    parser.add_argument("--max-chunk-mb", type=int, default=None)
    parser.add_argument("--max-chunk-seconds", type=float, default=None)
    parser.add_argument(
        "--preprocess-audio",
        choices=("auto", "always", "never"),
        default="auto",
    )
    parser.add_argument(
        "--large-file-strategy",
        choices=("quality", "fast", "legacy"),
        default="quality",
    )
    parser.add_argument("--speaker-map", type=Path, default=None)
    parser.add_argument("--apply-speaker-map", action="store_true")
    parser.add_argument("--remap-only", action="store_true")
    parser.add_argument("--inspect-speakers", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def _argv_has_flag(argv: Sequence[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in argv)


def _apply_large_file_strategy(args: argparse.Namespace, argv: Sequence[str]) -> None:
    if args.large_file_strategy == "quality":
        return

    if args.large_file_strategy == "fast":
        if not _argv_has_flag(argv, "--preprocess-audio"):
            args.preprocess_audio = "auto"
        if not _argv_has_flag(argv, "--chunking"):
            args.chunking = "auto"
        return

    if args.large_file_strategy == "legacy":
        if not _argv_has_flag(argv, "--preprocess-audio"):
            args.preprocess_audio = "never"
        if not _argv_has_flag(argv, "--chunking"):
            args.chunking = "auto"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    _apply_large_file_strategy(args, raw_argv)
    return args


def _validate_flags(args: argparse.Namespace, backend: BackendConfig) -> None:
    from .models import PROG, usage_error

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

    if backend.max_chunk_mb <= 0:
        raise usage_error(
            "--max-chunk-mb must be a positive integer.",
            "Pass a positive integer such as `--max-chunk-mb 24` or `--max-chunk-mb 15`.",
        )

    if backend.max_chunk_seconds <= 0:
        raise usage_error(
            "--max-chunk-seconds must be a positive number.",
            "Pass a positive number such as `--max-chunk-seconds 1200` or `90`.",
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
                "Pass a .json transcript file generated by butts.",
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
    from .models import PROG, failure, usage_error
    from .pipeline import run_transcription
    from .speakers import inspect_transcript_speakers, load_speaker_map, speaker_map_entry_count
    from .transcript import remap_existing_transcripts

    started_at = time.perf_counter()

    if not raw_argv:
        backend_cfg = config.resolve_backend_config()
        output.write_document(axi.home_document(backend_cfg), secrets=secrets)
        return

    if raw_argv[0] == "doctor":
        doctor_args = parse_args(raw_argv[1:])
        if doctor_args.show_help:
            output.write_document(axi.doctor_help_document(), secrets=secrets)
            return
        if doctor_args.inputs:
            raise usage_error(
                "Unexpected positional arguments for `doctor`.",
                f"Run `{PROG} doctor` with optional backend flags only.",
            )
        output.write_document(
            axi.doctor_document(_resolve_backend_for_args(doctor_args)),
            secrets=secrets,
        )
        return

    args = parse_args(raw_argv)

    if args.show_help:
        output.write_document(axi.help_document(), secrets=secrets)
        return

    if args.show_version:
        if len(raw_argv) > 1:
            raise usage_error(
                "--version takes no further arguments.",
                f"Run `{PROG} --version` on its own, or `{PROG} --help`.",
            )
        output.write_version(__version__)
        return

    backend_cfg = _resolve_backend_for_args(args)
    _validate_flags(args, backend_cfg)

    if args.remap_only or args.inspect_speakers:
        _validate_transcript_files(args.inputs)
    else:
        if backend_cfg.require_api_key and not backend_cfg.api_key:
            raise failure(
                "OPENAI_API_KEY environment variable must be set for the OpenAI backend.",
                (
                    "Export OPENAI_API_KEY=..., pass --api-key, or use `--backend local` "
                    "for a local STT endpoint."
                ),
            )
        _validate_input_files(args.inputs)

    speaker_map = None
    if args.speaker_map:
        speaker_map = load_speaker_map(args.speaker_map)
        count = speaker_map_entry_count(speaker_map)
        suffix = "entry" if count == 1 else "entries"
        output.log_verbose(args.verbose, f"[butts] Loaded speaker map with {count} {suffix}.")

    if args.inspect_speakers:
        inspections = inspect_transcript_speakers(args.inputs)
        output.write_document(axi.inspect_speakers_document(inspections), secrets=secrets)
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
        output.write_document(axi.remap_summary_document(results), secrets=secrets)
        return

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
    output.write_document(summary, secrets=secrets)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the CLI."""

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if _try_version_fast_path(raw_argv):
        return 0

    from . import config, output
    from .models import CliError, ExitCode

    api_key_flag: str | None = None
    config_flag: Path | None = None
    for index, token in enumerate(raw_argv):
        if token == "--api-key" and index + 1 < len(raw_argv):
            api_key_flag = raw_argv[index + 1]
        elif token.startswith("--api-key="):
            api_key_flag = token.split("=", 1)[1]
        elif token == "--config" and index + 1 < len(raw_argv):
            config_flag = Path(raw_argv[index + 1])
        elif token.startswith("--config="):
            config_flag = Path(token.split("=", 1)[1])

    secrets = config.effective_secrets(api_key=api_key_flag, config_path=config_flag)
    try:
        _execute(raw_argv, secrets)
        return int(ExitCode.OK)
    except CliError as error:
        return output.write_error(error, secrets=secrets)
    except Exception as exc:
        internal = CliError(
            ExitCode.FAILURE,
            f"Unexpected internal error: {exc}",
            "Rerun with `--verbose` to see diagnostic details on stderr.",
        )
        return output.write_error(internal, secrets=secrets)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
