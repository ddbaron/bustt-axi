"""Opt-in workspace session integrations for the local AXI home view."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import sys
from argparse import Namespace
from pathlib import Path
from tempfile import NamedTemporaryFile

from .models import PROG, failure

_TARGETS = {
    "claude": Path(".claude/settings.json"),
    "codex": Path(".codex/hooks.json"),
    "opencode": Path(".opencode/plugins/bustt-axi.js"),
}
_MARKER = "# bustt-axi workspace home"
_PLUGIN_MARKER = "// Managed by bustt-axi setup hooks\n"


def hooks_help_document() -> dict[str, object]:
    """Reference for the opt-in session integration."""

    return {
        "usage": f"{PROG} setup hooks --agent claude|codex|opencode [operation]",
        "description": "Manage workspace-local session context and activity capture.",
        "flags": [
            "--agent claude|codex|opencode: required target",
            "--status: report the managed integration without writing",
            "--dry-run: preview installation or repair without writing",
            "--uninstall: remove the managed integration (default operation: install or repair)",
            "-h, --help: show this help",
        ],
        "examples": [
            f"{PROG} setup hooks --agent claude",
            f"{PROG} setup hooks --agent codex --status",
            f"{PROG} setup hooks --agent opencode --uninstall",
        ],
    }


def _command() -> str:
    """Return a shell command that invokes this CLI."""

    executable = Path(sys.argv[0]).absolute()
    found = shutil.which(PROG)
    if found and Path(found).resolve() == executable.resolve():
        return shlex.quote(PROG)
    if executable.name == PROG and executable.is_file() and os.access(executable, os.X_OK):
        return shlex.quote(str(executable))
    return f"{shlex.quote(sys.executable)} -m butts_cli.cli"


def _opencode_plugin(command: str) -> str:
    # The system transform can run more than once per session. Read local state each
    # time so subsequent requests can see transcripts created during the same session.
    return (
        _PLUGIN_MARKER
        + f"""export const BusttAxi = async ({{ $, directory }}) => {{
  const sessions = new Map()
  return {{
    "experimental.chat.system.transform": async (_input, output) => {{
      const result = await $`sh -c ${{{json.dumps(command)}}}`.cwd(directory).quiet().nothrow()
      if (result.exitCode === 0) output.system.push(result.text())
    }},
    "tool.execute.after": async (input) => {{
      const command = input.args?.command
      if (input.tool !== "bash" || typeof command !== "string" ||
          command.length > 16384 || !command.includes("bustt-axi")) return
      const commands = sessions.get(input.sessionID) ?? []
      sessions.delete(input.sessionID)
      sessions.set(input.sessionID, [...commands.slice(-31), command])
      if (sessions.size > 16) sessions.delete(sessions.keys().next().value)
    }},
    event: async ({{ event }}) => {{
      const id = event.properties?.sessionID ?? event.properties?.info?.id
      if (event.type !== "session.idle" && event.type !== "session.deleted") return
      const commands = sessions.get(id)
      if (!commands) return
      if (event.type === "session.deleted") sessions.delete(id)
      const payload = JSON.stringify({{ session_id: id, commands }})
      const capture = {json.dumps(command + " context end")}
      await $`sh -c ${{capture}} < ${{new Response(payload)}}`.cwd(directory).quiet().nothrow()
    }},
  }}
}}
"""
    )


def _managed_hook(entry: object) -> bool:
    if not isinstance(entry, dict):
        raise ValueError("Hooks must contain objects")
    command = entry.get("command")
    return isinstance(command, str) and command.endswith(f" {_MARKER}")


def _update_event(
    groups: object, event: str, command: str
) -> tuple[list[dict], list[dict], list[dict], dict]:
    if not isinstance(groups, list):
        raise ValueError(f"Expected {event} to be a JSON array")
    entry = {"type": "command", "command": f"{command} {_MARKER}"}
    installed_groups = []
    cleaned_groups = []
    managed = []
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("hooks"), list):
            raise ValueError(f"Expected a {event} group with a hooks array")
        installed_hooks = []
        cleaned_hooks = []
        for hook in group["hooks"]:
            if _managed_hook(hook):
                if not managed:
                    installed_hooks.append(entry)
                managed.append(hook)
            else:
                installed_hooks.append(hook)
                cleaned_hooks.append(hook)
        if installed_hooks or not group["hooks"]:
            installed_groups.append({**group, "hooks": installed_hooks})
        if cleaned_hooks or not group["hooks"]:
            cleaned_groups.append({**group, "hooks": cleaned_hooks})

    if not managed:
        installed_groups.append({"hooks": [entry]})

    return installed_groups, cleaned_groups, managed, entry


def _updated_json(original: str | None, command: str) -> tuple[bool, str, dict[str, object]]:
    """Update both events while retaining unrelated hook groups and settings."""

    settings = {} if original is None else json.loads(original)
    if not isinstance(settings, dict):
        raise ValueError("Expected a JSON object")
    hooks = settings.get("hooks", {})
    if not isinstance(hooks, dict):
        raise ValueError("Expected hooks to be a JSON object")

    installed, without = hooks.copy(), hooks.copy()
    present, current = False, True
    for event, suffix in (("SessionStart", ""), ("SessionEnd", " context end")):
        groups, cleaned, managed, entry = _update_event(
            hooks.get(event, []), event, command + suffix
        )
        installed[event] = groups
        if cleaned:
            without[event] = cleaned
        elif managed:
            without.pop(event, None)
        present = present or bool(managed)
        current = current and managed == [entry]

    replacement = (
        original if current else json.dumps({**settings, "hooks": installed}, indent=2) + "\n"
    )
    assert replacement is not None
    return present, replacement, {**settings, "hooks": without}


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(content.encode("utf-8"))
            file.flush()
            if path.exists():
                temporary.chmod(stat.S_IMODE(path.stat().st_mode))
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _fix_guidance(agent: str, path: Path, *, uninstall: bool = False) -> str:
    """Return the next step for an unmanaged file that blocks the operation."""

    if uninstall:
        return f"No managed {agent} integration exists at {path}; nothing to remove."
    return f"Remove or rename {path}, then retry."


def _next_step(agent: str, status: str) -> str:
    """Return the command that follows the reported status."""

    if status in {"installed", "already installed", "repaired"}:
        return f"{PROG} setup hooks --agent {agent} --uninstall"
    return f"{PROG} setup hooks --agent {agent}"


def setup_hooks(args: Namespace) -> dict[str, object]:
    """Report, preview, install, repair, or remove one managed project integration."""

    path = _TARGETS[args.agent]
    command = _command()
    blocked: str | None = None
    unreadable: str | None = None
    try:
        if path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink():
            raise ValueError("Integration path must stay inside the workspace")
        original = path.read_text(encoding="utf-8") if path.exists() else None

        present = original is not None
        replacement: str | None = None
        removed: str | None = None
        if args.agent == "opencode":
            if present and original is not None and not original.startswith(_PLUGIN_MARKER):
                blocked = "unmanaged plugin present"
            else:
                replacement = _opencode_plugin(command)
        else:
            try:
                present, replacement, without = _updated_json(original, command)
                removed = json.dumps(without, indent=2) + "\n"
            except ValueError as exc:
                unreadable = str(exc)

        if unreadable is not None:
            if not (args.status or args.dry_run):
                action = "remove" if args.uninstall else "manage"
                raise failure(
                    f"Cannot {action} the {args.agent} integration at {path}: "
                    f"settings could not be read ({unreadable}).",
                    f"Fix the JSON in {path}, then retry.",
                )
            status = f"blocked (settings could not be read: {unreadable})"
        elif blocked is not None:
            if not (args.status or args.dry_run or args.uninstall):
                raise failure(
                    f"Cannot manage {args.agent} integration at {path}: {blocked}.",
                    _fix_guidance(args.agent, path),
                )
            status = f"not installed ({blocked})"
        elif args.status:
            status = (
                "installed"
                if present and replacement == original
                else ("repair needed" if present else "not installed")
            )
        elif args.uninstall:
            status = "removed" if present else "not installed"
            if present:
                if removed is None:
                    path.unlink()
                else:
                    _atomic_write(path, removed)
        elif replacement == original:
            status = "already installed"
        else:
            assert replacement is not None
            status = (
                ("would repair" if present else "would install")
                if args.dry_run
                else ("repaired" if present else "installed")
            )
            if not args.dry_run:
                _atomic_write(path, replacement)

        if unreadable is not None:
            help_line = f"Fix the JSON in {path}, then retry."
        elif blocked is not None:
            help_line = _fix_guidance(args.agent, path, uninstall=args.uninstall)
        else:
            help_line = _next_step(args.agent, status)
        doc: dict[str, object] = {
            "agent": args.agent,
            "path": str(path),
            "status": status,
            "help": [help_line, PROG],
        }
        if args.agent == "codex" and not args.uninstall:
            doc["activation"] = "Enable hooks in Codex via [features] hooks = true if disabled."
        return doc
    except (OSError, ValueError) as exc:
        raise failure(
            f"Cannot manage {args.agent} integration at {path}: {exc}",
            "Check the workspace file and permissions, then retry.",
        ) from exc
