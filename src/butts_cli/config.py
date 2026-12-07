"""Backend configuration resolution across CLI flags, environment, and config file."""

from __future__ import annotations

import json
import os
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .models import (
    DEFAULT_MAX_CHUNK_MB,
    DEFAULT_MAX_CHUNK_SECONDS,
    DEFAULT_TRANSCRIPTION_MODEL,
    LOCAL_DEFAULT_BASE_URL,
    LOCAL_DEFAULT_MAX_CHUNK_MB,
    LOCAL_DEFAULT_MAX_CHUNK_SECONDS,
    LOCAL_DEFAULT_MODEL,
    OPENAI_DEFAULT_BASE_URL,
    OPENAI_RATE_PER_MINUTE_USD,
    PROG,
    BackendConfig,
    failure,
    usage_error,
)

DEFAULT_CONFIG_RELPATH = Path(".config") / "butts" / "config.json"


def default_config_path(home: Path | None = None) -> Path:
    """Return the default user config file path."""

    base = Path.home() if home is None else home
    return base / DEFAULT_CONFIG_RELPATH


def _parse_bool(value: Any, source: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise usage_error(
        f"Invalid boolean value for {source}: {value!r}.",
        f"Use true/false (or --diarize / --no-diarize). Run `{PROG} --help` for options.",
    )


def _validate_base_url(raw: str, source: str) -> str:
    value = raw.strip()
    parts = urllib.parse.urlsplit(value)
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc or not parts.hostname:
        raise usage_error(
            f"Invalid {source}: {value!r} must be an http:// or https:// URL with a host.",
            f"Pass e.g. `--base-url {LOCAL_DEFAULT_BASE_URL}` or unset the override.",
        )
    return value.rstrip("/")


def _is_openai_host(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host == "api.openai.com"


def _build_transcriptions_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/audio/transcriptions"):
        return trimmed
    return f"{trimmed}/audio/transcriptions"


def load_config_file(
    config_path: Path | None,
    *,
    environ: Mapping[str, str],
    home: Path | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """Load optional JSON configuration file."""

    explicit = config_path is not None
    if config_path is None:
        env_path = environ.get("BUTTS_CONFIG", "").strip()
        if env_path:
            config_path = Path(env_path)
            explicit = True
        else:
            candidate = default_config_path(home)
            if not candidate.exists():
                return {}, None
            config_path = candidate

    if not config_path.exists():
        if explicit:
            raise failure(
                f"Config file not found: {config_path}",
                f"Create {config_path} or omit --config / BUTTS_CONFIG.",
            )
        return {}, None

    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise failure(
            f"Config file {config_path} is not valid JSON: {exc}",
            f"Fix the JSON syntax in {config_path} or pass a different --config file.",
        ) from exc

    if not isinstance(data, dict):
        raise failure(
            f"Config file {config_path} must contain a JSON object.",
            f"Store settings as a JSON object in {config_path}.",
        )
    return data, config_path


def resolve_backend_config(
    *,
    backend: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    diarize: bool | None = None,
    max_chunk_mb: int | None = None,
    max_chunk_seconds: float | None = None,
    large_file_strategy: str = "quality",
    config_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> BackendConfig:
    """Resolve effective backend settings from flags > env > config > defaults."""

    env = os.environ if environ is None else environ
    cfg, loaded_config_path = load_config_file(config_path, environ=env, home=home)

    raw_backend = (
        backend
        or env.get("BUTTS_BACKEND", "").strip()
        or str(cfg.get("backend", "")).strip()
        or "openai"
    ).lower()
    if raw_backend not in {"openai", "local"}:
        raise usage_error(
            f"Unsupported backend {raw_backend!r}. Expected 'openai' or 'local'.",
            "Use `--backend openai` or `--backend local` (or set BUTTS_BACKEND).",
        )

    is_local_preset = raw_backend == "local"

    # Base URL resolution
    explicit_url = (
        (base_url.strip() if base_url else "")
        or env.get("BUTTS_BASE_URL", "").strip()
        or env.get("OPENAI_API_BASE", "").strip()
        or str(cfg.get("base_url", "")).strip()
    )
    direct_transcriptions_url = env.get("OPENAI_AUDIO_TRANSCRIPTIONS_URL", "").strip()

    if explicit_url:
        resolved_base = _validate_base_url(explicit_url, "base URL")
        transcriptions_url = _build_transcriptions_url(resolved_base)
    elif not is_local_preset and direct_transcriptions_url:
        transcriptions_url = _validate_base_url(
            direct_transcriptions_url, "OPENAI_AUDIO_TRANSCRIPTIONS_URL"
        )
        resolved_base = transcriptions_url.removesuffix("/audio/transcriptions")
    else:
        resolved_base = LOCAL_DEFAULT_BASE_URL if is_local_preset else OPENAI_DEFAULT_BASE_URL
        transcriptions_url = _build_transcriptions_url(resolved_base)

    uses_openai_host = _is_openai_host(transcriptions_url)

    # Model resolution
    default_model = LOCAL_DEFAULT_MODEL if is_local_preset else DEFAULT_TRANSCRIPTION_MODEL
    resolved_model = (
        (model.strip() if model else "")
        or env.get("BUTTS_MODEL", "").strip()
        or str(cfg.get("model", "")).strip()
        or default_model
    )

    # API key resolution (optional for local or custom non-OpenAI base URL)
    resolved_key = (
        (api_key.strip() if api_key else "")
        or env.get("BUTTS_API_KEY", "").strip()
        or env.get("OPENAI_API_KEY", "").strip()
        or str(cfg.get("api_key", "")).strip()
    )
    require_api_key = (not is_local_preset) and uses_openai_host

    # Diarization mode resolution
    if diarize is not None:
        resolved_diarize = diarize
    elif env.get("BUTTS_DIARIZE", "").strip():
        resolved_diarize = _parse_bool(env["BUTTS_DIARIZE"], "BUTTS_DIARIZE")
    elif "diarize" in cfg and cfg["diarize"] is not None:
        resolved_diarize = _parse_bool(cfg["diarize"], "config.diarize")
    else:
        resolved_diarize = not is_local_preset

    # Cost rate resolution
    if "rate_per_minute_usd" in cfg and cfg["rate_per_minute_usd"] is not None:
        try:
            rate = float(cfg["rate_per_minute_usd"])
        except (TypeError, ValueError) as exc:
            raise usage_error(
                "config.rate_per_minute_usd must be a non-negative number.",
                f"Fix rate_per_minute_usd in {loaded_config_path}.",
            ) from exc
    else:
        rate = OPENAI_RATE_PER_MINUTE_USD if uses_openai_host else 0.0

    # Chunk limits resolution
    default_mb = LOCAL_DEFAULT_MAX_CHUNK_MB if is_local_preset else DEFAULT_MAX_CHUNK_MB
    default_seconds = (
        LOCAL_DEFAULT_MAX_CHUNK_SECONDS if is_local_preset else DEFAULT_MAX_CHUNK_SECONDS
    )

    if max_chunk_mb is not None:
        resolved_mb = max_chunk_mb
    elif env.get("BUTTS_MAX_CHUNK_MB", "").strip():
        try:
            resolved_mb = int(env["BUTTS_MAX_CHUNK_MB"])
        except ValueError as exc:
            raise usage_error(
                "BUTTS_MAX_CHUNK_MB must be a positive integer.",
                "Set BUTTS_MAX_CHUNK_MB to an integer such as 15 or 24.",
            ) from exc
    elif "max_chunk_mb" in cfg and cfg["max_chunk_mb"] is not None:
        resolved_mb = int(cfg["max_chunk_mb"])
    else:
        resolved_mb = default_mb

    if max_chunk_seconds is not None:
        resolved_seconds = max_chunk_seconds
    elif env.get("BUTTS_MAX_CHUNK_SECONDS", "").strip():
        try:
            resolved_seconds = float(env["BUTTS_MAX_CHUNK_SECONDS"])
        except ValueError as exc:
            raise usage_error(
                "BUTTS_MAX_CHUNK_SECONDS must be a positive number.",
                "Set BUTTS_MAX_CHUNK_SECONDS to a number such as 90 or 1200.",
            ) from exc
    elif "max_chunk_seconds" in cfg and cfg["max_chunk_seconds"] is not None:
        resolved_seconds = float(cfg["max_chunk_seconds"])
    else:
        resolved_seconds = default_seconds
        if large_file_strategy == "fast":
            resolved_seconds = min(resolved_seconds, 600.0)

    return BackendConfig(
        name=raw_backend,
        base_url=resolved_base,
        transcriptions_url=transcriptions_url,
        model=resolved_model,
        api_key=resolved_key,
        diarize=resolved_diarize,
        rate_per_minute_usd=rate,
        max_chunk_mb=resolved_mb,
        max_chunk_seconds=resolved_seconds,
        require_api_key=require_api_key,
        config_path=str(loaded_config_path) if loaded_config_path else None,
    )


def effective_secrets(
    *,
    api_key: str | None = None,
    config_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> tuple[str, ...]:
    """Collect any configured API keys so the output boundary can redact them."""

    env = os.environ if environ is None else environ
    found: list[str] = []
    for candidate in (
        api_key or "",
        env.get("BUTTS_API_KEY", ""),
        env.get("OPENAI_API_KEY", ""),
    ):
        trimmed = candidate.strip()
        if trimmed and trimmed not in found:
            found.append(trimmed)

    try:
        cfg, _ = load_config_file(config_path, environ=env, home=home)
    except Exception:
        cfg = {}
    cfg_key = str(cfg.get("api_key", "")).strip()
    if cfg_key and cfg_key not in found:
        found.append(cfg_key)
    return tuple(found)
