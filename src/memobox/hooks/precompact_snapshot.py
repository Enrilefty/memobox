from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from threading import Timer
from typing import Any

from memobox._files import load_json
from memobox.models import MemoryMail, SourceRef
from memobox.store import JsonMemoBoxStore

SECRET_KEY_RE = re.compile(
    r"api[_-]?key|authorization|cookie|credential|password|private[_-]?key|secret|token",
    re.IGNORECASE,
)
# Check each identifier once, at its start. The lookahead checks for a sensitive
# component ending at a separator or camelCase boundary. Keep the assignment
# match outside it so a failed delimiter never retries every possible suffix.
SECRET_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])"
    rf"(?=[A-Za-z0-9_-]*(?i:(?:{SECRET_KEY_RE.pattern})s?)(?:(?![A-Za-z])|(?<=[a-z])(?=[A-Z])))"
    r"""([A-Za-z0-9_-]+)["']?\s*[:=]\s*[^\r\n]*"""
)
URL_AUTH_RE = re.compile(r"(://)[^/\s?#]+@")
TOKEN_RE = re.compile(
    r"(?i)\b(?:bearer\s+[^\s,;]+|(?:sk-|gh[pousr]_|github_pat_)[\w-]{6,}|AKIA[A-Z0-9]{16})"
)
# Leave a second "Basic" available to start its own credential match.
BASIC_RE = re.compile(r"\b(?i:basic[ \t]+(?!basic[ \t]))([A-Za-z0-9+/]+={0,2})(?![\w+/=-])")
SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)
MAX_TEXT_VALUE = 4000
MAX_METADATA = 256
MAX_GIT_BYTES = 64 * 1024
MAX_STDIN_BYTES = 1024 * 1024
MAX_DEPTH = 32


def main(argv: list[str] | None = None, stdin_text: str | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="memobox-precompact-snapshot",
        description="Write a MemoBox checkpoint before Codex compacts thread context.",
    )
    parser.add_argument("--store", default=os.environ.get("MEMOBOX_STORE", ".memobox"))
    parser.add_argument("--project", default="")
    parser.add_argument("--trigger", default="")
    parser.add_argument(
        "--init",
        action="store_true",
        help="Create the MemoBox store when it does not already exist.",
    )
    args = parser.parse_args(argv)

    if env_truthy("MEMOBOX_PRECOMPACT_DISABLED"):
        print("memobox precompact hook skipped: disabled by environment", file=sys.stderr)
        return 0

    try:
        return write_checkpoint(args, stdin_text)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        # Store errors can include payload text. Keep diagnostics free of user data.
        print(f"memobox precompact hook skipped: {type(exc).__name__}", file=sys.stderr)
        return 0


def read_input(stdin_text: str | None) -> str:
    if stdin_text is None:
        raw = getattr(sys.stdin, "buffer", sys.stdin).read(MAX_STDIN_BYTES + 1)
    else:
        raw = stdin_text[: MAX_STDIN_BYTES + 1]
    if isinstance(raw, str):
        # Match the byte decoder's U+FFFD replacement (encoding would use '?').
        raw = SURROGATE_RE.sub("\ufffd", raw).encode("utf-8")
    if len(raw) > MAX_STDIN_BYTES:
        raise ValueError("Hook input too large")
    return raw.decode("utf-8", errors="replace")


def write_checkpoint(args: argparse.Namespace, stdin_text: str | None) -> int:
    cwd = Path.cwd()
    store_root = Path(args.store).expanduser()
    if not store_root.is_absolute():
        store_root = cwd / store_root

    if store_root.is_symlink() or (store_root.exists() and not store_root.is_dir()):
        raise ValueError("Expected a store directory")
    if not store_root.exists() and not (args.init or env_truthy("MEMOBOX_PRECOMPACT_INIT")):
        print("memobox precompact hook skipped: store not found", file=sys.stderr)
        return 0

    payload = sanitize(parse_payload(read_input(stdin_text)))
    trigger = (
        sanitize(args.trigger.strip())
        or find_payload_value(payload, ["trigger", "reason", "compact_trigger"])
        or "unknown"
    )[:MAX_METADATA]
    thread_ref = find_payload_value(
        payload, ["thread_id", "threadId", "session_id", "conversationId", "conversation_id"]
    )[:MAX_METADATA]
    git = sanitize(git_snapshot(cwd))
    project = (
        sanitize(args.project.strip())
        or find_payload_value(payload, ["project", "repository", "repo"])
        or sanitize(cwd.name)
    )[:MAX_METADATA]
    workspace = sanitize(str(cwd))

    store = JsonMemoBoxStore(store_root)
    mail = MemoryMail(
        id="",
        subject=f"Codex pre-compact checkpoint ({trigger})",
        summary=f"Codex PreCompact hook fired before {trigger} context compaction in {project}.",
        project=project,
        workspace=workspace,
        team="",
        role="codex-hook",
        tags=["codex", "precompact", "context", "checkpoint"],
        status="needs_review",
        context=build_context(trigger, workspace, git, payload),
        decisions=[],
        next_actions=["Review this automatic checkpoint and promote or archive it."],
        risks=[
            "Hook payload content depends on the Codex host version.",
            "Full transcript capture is not guaranteed unless Codex includes it in the hook input.",
        ],
        source_refs=[
            SourceRef(
                kind="codex-hook",
                ref=str(thread_ref or "precompact"),
                note="PreCompact hook payload",
            )
        ],
    )
    trace_event: dict[str, Any] = {
        "event": "codex_precompact",
        "trigger": trigger,
        "cwd": workspace,
        "payload_metadata": selected_payload_fields(payload),
        "git": git,
    }
    if env_truthy("MEMOBOX_PRECOMPACT_INCLUDE_PAYLOAD"):
        trace_event["payload"] = payload

    stored = store.add_mail(
        mail,
        raw_trace=[trace_event],
    )
    print(stored.id)
    return 0


def parse_payload(raw_stdin: str) -> dict[str, Any]:
    text = raw_stdin.strip()
    if not text:
        return {}
    try:
        parsed = load_json(text)
    except json.JSONDecodeError:
        return {"text": text, "format": "text"}
    if isinstance(parsed, dict):
        return parsed
    return {"value": parsed}


def sanitize(value: Any, depth: int = 0) -> Any:
    if depth >= MAX_DEPTH:
        raise ValueError("Hook input exceeds maximum nesting")
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_text = redact(str(key))
            if SECRET_KEY_RE.search(str(key)):
                sanitized[key_text] = "[REDACTED]"
            else:
                sanitized[key_text] = sanitize(item, depth + 1)
        return sanitized
    if isinstance(value, list):
        return [sanitize(item, depth + 1) for item in value]
    if isinstance(value, str):
        return redact(value)
    return value


def _redact_basic(match: re.Match[str]) -> str:
    # Ordinary words can be valid Base64. Require a decoded user:password pair.
    try:
        decoded = base64.b64decode(match[1], validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return match[0]
    return "[REDACTED]" if ":" in decoded else match[0]


def redact(value: str) -> str:
    # JSON escapes can introduce lone surrogates after read_input().
    value = SURROGATE_RE.sub("\ufffd", value)
    value = PRIVATE_KEY_RE.sub("[REDACTED]", value)
    value = URL_AUTH_RE.sub(r"\1[REDACTED]@", value)
    value = SECRET_TEXT_RE.sub(r"\1=[REDACTED]", value)
    value = TOKEN_RE.sub("[REDACTED]", value)
    value = BASIC_RE.sub(_redact_basic, value)
    if len(value) <= MAX_TEXT_VALUE:
        return value
    suffix = "...[truncated]"
    return value[: MAX_TEXT_VALUE - len(suffix)] + suffix


def find_payload_value(payload: dict[str, Any], keys: list[str]) -> str:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def git_snapshot(cwd: Path) -> dict[str, str]:
    return {
        "branch": run_git(cwd, ["branch", "--show-current"]),
        "head": run_git(cwd, ["rev-parse", "--short", "HEAD"]),
        "status": run_git(cwd, ["status", "--short"]),
    }


def run_git(cwd: Path, args: list[str]) -> str:
    # Bound the pipe read itself. A huge status should never fill hook memory
    # or be persisted with a credential cut in half at the read boundary.
    try:
        with subprocess.Popen(
            ["git", "--no-optional-locks", *args],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as process:
            timer = Timer(2, process.kill)
            timer.start()
            try:
                output = process.stdout.read(MAX_GIT_BYTES + 1)
                if len(output) > MAX_GIT_BYTES:
                    process.kill()
                    return ""
                if process.wait() != 0:
                    return ""
                return output.decode("utf-8", errors="replace").strip()
            finally:
                timer.cancel()
                timer.join()
    except OSError:
        return ""


def build_context(trigger: str, cwd: str, git: dict[str, str], payload: dict[str, Any]) -> str:
    lines = [
        "Codex PreCompact hook fired before context compaction.",
        "",
        f"Trigger: {trigger}",
        f"Workspace: {cwd}",
    ]
    if git.get("branch"):
        lines.append(f"Git branch: {git['branch']}")
    if git.get("head"):
        lines.append(f"Git HEAD: {git['head']}")
    lines.append(f"Git status: {git.get('status') or 'clean or unavailable'}")

    selected = selected_payload_fields(payload)
    if selected:
        lines.extend(["", "Hook payload fields:"])
        for key, value in selected.items():
            lines.append(f"- {key}: {value}")

    lines.extend(
        [
            "",
            "This checkpoint is automatic and marked needs_review.",
            "It records hook metadata and local repository state.",
            "It does not guarantee full transcript capture unless Codex includes transcript content in the hook input.",
        ]
    )
    return "\n".join(lines)


def selected_payload_fields(payload: dict[str, Any]) -> dict[str, str]:
    keys = [
        "trigger",
        "reason",
        "thread_id",
        "threadId",
        "session_id",
        "conversationId",
        "conversation_id",
        "model",
        "cwd",
    ]
    selected: dict[str, str] = {}
    for key in keys:
        value = payload.get(key)
        if isinstance(value, (str, int, float, bool)):
            selected[key] = str(value)[:MAX_METADATA]
    return selected


def env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    raise SystemExit(main())
