from __future__ import annotations

import json
import os
import re
import stat
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from memobox._files import (
    JSONSchemaError,
    atomic_write,
    file_lock,
    fsync_directory,
    load_json,
)
from memobox.models import (
    IndexEntry,
    MemoryMail,
    MemoryStatus,
    SourceRef,
    utc_now_iso,
    validate_mail_id,
    validate_status,
)


class MemoBoxStoreError(RuntimeError):
    pass


class _InvalidTrace(MemoBoxStoreError):
    def __init__(self, path: Path, line: int, reason: Exception):
        self.line = line
        super().__init__(f"Invalid raw trace {path} at line {line}: {reason}")


class JsonMemoBoxStore:
    """File-backed MemoBox store with mails as its source of truth."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        self.index_path = self.root / "index.json"
        self.mails_dir = self.root / "mails"
        self.traces_dir = self.root / "traces"
        self.lock_path = self.root / ".lock"

    def initialize(self) -> None:
        self._prepare_directories()
        with self._exclusive_lock():
            self._initialize_unlocked()

    def add_mail(
        self,
        mail: MemoryMail,
        raw_trace: Iterable[dict[str, Any] | str] | None = None,
    ) -> MemoryMail:
        trace = self._serialize_raw_trace(raw_trace) if raw_trace is not None else None
        prepared = self._prepare_mail(mail)
        self._prepare_directories()
        with self._exclusive_lock():
            # The caller may have supplied an existing but empty directory.
            self._initialize_unlocked()
            self._insert_unlocked(prepared, trace)
        # Preserve the successful add API, including the caller's generated ID.
        mail.id = prepared.id
        mail.created_at = prepared.created_at
        mail.updated_at = prepared.updated_at
        mail.supersedes = prepared.supersedes
        mail.source_refs = prepared.source_refs
        return mail

    def _prepare_mail(self, mail: MemoryMail) -> MemoryMail:
        if mail.id == "":
            if not isinstance(mail.subject, str):
                raise JSONSchemaError("subject must be a string")
            mail = replace(mail, id=self.generate_id(mail.subject))
        validate_mail_id(mail.id)
        # Revalidate mutable fields and copy nested lists before adding provenance.
        data = mail.to_dict()
        now = utc_now_iso()
        for key in ("created_at", "updated_at"):
            if data[key] == "":
                data[key] = now
        mail = MemoryMail.from_dict(data)
        mail.updated_at = now
        mail.supersedes = list(dict.fromkeys(mail.supersedes))
        if mail.id in mail.supersedes:
            raise ValueError("A memory mail cannot supersede itself")
        return mail

    def merge_mails(
        self,
        ids: list[str],
        build: Callable[[list[MemoryMail]], MemoryMail],
        *,
        archive_sources: bool = True,
    ) -> MemoryMail:
        """Read, combine and optionally archive distinct sources under one lock."""
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise ValueError("Merge requires at least two distinct memory ids with no duplicates")
        self._check_directories()
        with self._exclusive_lock():
            sources = [self._open_mail_unlocked(mail_id) for mail_id in ids]
            merged = self._prepare_mail(build(sources))
            return self._insert_unlocked(merged, None, ids if archive_sources else ())

    def _insert_unlocked(
        self, mail: MemoryMail, trace: str | None, archive: Iterable[str] = ()
    ) -> MemoryMail:
        mails = self._validated_mails_unlocked()
        for path in (self.mail_path(mail.id), self.trace_path(mail.id)):
            if self._check_file(path) is not None:
                raise MemoBoxStoreError(f"Memory mail or trace already exists: {path}")

        changes = {mail.id: mail}
        for source_id in archive:
            changes[source_id] = replace(
                mails[source_id], status="archived", updated_at=mail.updated_at
            )
        refs = {(ref.kind, ref.ref) for ref in mail.source_refs}
        for old_id in mail.supersedes:
            if old_id not in mails:
                raise KeyError(f"Memory mail body not found: {old_id}")
            changes[old_id] = replace(mails[old_id], status="stale", updated_at=mail.updated_at)
            if ("memobox", old_id) not in refs:
                mail.source_refs.append(SourceRef("memobox", old_id, "superseded memory"))

        files = {
            self.mail_path(key): self._json_text(value.to_dict()) for key, value in changes.items()
        }
        if trace is not None:
            files[self.trace_path(mail.id)] = trace
        self._apply_unlocked(mails | changes, files)
        return mail

    def list_index(self) -> list[IndexEntry]:
        self._check_directories()
        with file_lock(self.lock_path, read_only=True):
            entries, issues, _ = self._scan_index_unlocked()
            if issues:
                raise MemoBoxStoreError(f"{self.index_path}: {issues[0]['message']}")
            return list(entries.values())

    def get_index_entry(self, mail_id: str) -> IndexEntry:
        validate_mail_id(mail_id)
        for entry in self.list_index():
            if entry.id == mail_id:
                return entry
        raise KeyError(f"Memory mail not found in index: {mail_id}")

    def open_mail(self, mail_id: str) -> MemoryMail:
        validate_mail_id(mail_id)
        self._check_directories(mail_id)
        with file_lock(self.lock_path, read_only=True):
            return self._open_mail_unlocked(mail_id)

    def update_status(self, mail_id: str, status: MemoryStatus) -> MemoryMail:
        validate_mail_id(mail_id)
        validate_status(status)
        self._check_directories(mail_id)
        with self._exclusive_lock():
            mails = self._validated_mails_unlocked()
            if mail_id not in mails:
                raise KeyError(f"Memory mail body not found: {mail_id}")
            mail = mails[mail_id]
            mail.status = status
            mail.updated_at = utc_now_iso()
            self._apply_unlocked(mails, {self.mail_path(mail_id): self._json_text(mail.to_dict())})
            return mail

    def delete_mail(self, mail_id: str) -> None:
        validate_mail_id(mail_id)
        self._check_directories(mail_id)
        with self._exclusive_lock():
            mails = self._validated_mails_unlocked()
            if mail_id not in mails:
                raise KeyError(f"Memory mail body not found: {mail_id}")
            if any(mail_id in mail.supersedes for mail in mails.values()):
                raise MemoBoxStoreError(
                    f"Cannot delete superseded mail still referenced: {mail_id}"
                )
            del mails[mail_id]
            self._apply_unlocked(
                mails, {self.mail_path(mail_id): None, self.trace_path(mail_id): None}
            )

    def write_raw_trace(
        self,
        mail_id: str,
        raw_trace: Iterable[dict[str, Any] | str],
    ) -> None:
        validate_mail_id(mail_id)
        payload = self._serialize_raw_trace(raw_trace)
        self._check_directories(mail_id)
        with self._exclusive_lock():
            self._open_mail_unlocked(mail_id)
            path = self.trace_path(mail_id)
            self._check_file(path)
            self.traces_dir.mkdir(mode=0o700, exist_ok=True)
            self._atomic_write_text(path, payload)

    def open_raw_trace(self, mail_id: str) -> list[dict[str, Any]]:
        path = self.trace_path(mail_id)
        self._check_directories()
        with file_lock(self.lock_path, read_only=True):
            if self._check_file(path) is None:
                return []
            try:
                return list(self._trace_events(path))
            except OSError as exc:
                raise MemoBoxStoreError(f"Cannot read raw trace {path}: {exc}") from exc

    def verify(self) -> dict[str, Any]:
        """Inspect store consistency without repairing or deleting user data."""
        try:
            self._check_directories(check_index=False)
            with file_lock(self.lock_path, read_only=True):
                return self._verify_unlocked()
        except (MemoBoxStoreError, OSError) as exc:
            code = (
                "missing_store"
                if not self.root.is_symlink() and not self.root.exists()
                else "invalid_store"
            )
            return {
                "ok": False,
                "root": str(self.root),
                "mail_files": 0,
                "valid_mails": 0,
                "index_entries": 0,
                "valid_index_entries": 0,
                "trace_files": 0,
                "issues": [self._issue(code, self.root, str(exc))],
            }

    def rebuild_index(self) -> dict[str, Any]:
        """Rebuild the derived index if every mail body is valid."""
        self._check_directories()
        with self._exclusive_lock():
            mails, mail_issues, _ = self._scan_mails_unlocked()
            if mail_issues:
                report = self._verify_unlocked()
                report.update({"rebuilt": False, "indexed_mails": 0})
                return report
            self._atomic_write_text(self.index_path, self._index_text(mails))
            report = self._verify_unlocked()
            report.update({"rebuilt": True, "indexed_mails": len(mails)})
            return report

    def mail_path(self, mail_id: str) -> Path:
        validate_mail_id(mail_id)
        return self.mails_dir / f"{mail_id}.json"

    def trace_path(self, mail_id: str) -> Path:
        validate_mail_id(mail_id)
        return self.traces_dir / f"{mail_id}.jsonl"

    def generate_id(self, subject: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", subject.strip().lower()).strip("-")
        slug = slug[:48] or "memory"
        timestamp = utc_now_iso().replace("+00:00", "Z")
        timestamp = re.sub(r"[^0-9TZ]", "", timestamp)
        return f"{timestamp}-{slug}-{uuid.uuid4().hex[:8]}"

    def _check_directories(
        self, mail_id: str | None = None, *, create: bool = False, check_index: bool = True
    ) -> None:
        for directory in (self.root, self.mails_dir, self.traces_dir):
            if directory.is_symlink():
                raise MemoBoxStoreError(f"Store directory must not be a symlink: {directory}")
            if directory.exists() and not directory.is_dir():
                raise MemoBoxStoreError(f"Expected store directory: {directory}")
            if not create and directory != self.traces_dir and not directory.is_dir():
                if mail_id is not None:
                    raise KeyError(f"Memory mail body not found: {mail_id}")
                raise MemoBoxStoreError(f"Missing store directory: {directory}")
        self._check_file(self.lock_path)
        if check_index:
            self._check_file(self.index_path)

    @staticmethod
    def _check_file(path: Path) -> int | None:
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(mode):
            raise MemoBoxStoreError(f"Store file must not be a symlink: {path}")
        if not stat.S_ISREG(mode):
            raise MemoBoxStoreError(f"Expected regular store file: {path}")
        return stat.S_IMODE(mode)

    def _prepare_directories(self) -> None:
        self._check_directories(create=True)
        if not self.root.exists():
            # Publish a complete empty store before the first transaction. Even
            # a failed lock or rollback then leaves a readable empty index.
            self.root.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.root.parent) as tmp:
                staged = Path(tmp)
                for directory in (self.mails_dir, self.traces_dir):
                    (staged / directory.name).mkdir(mode=0o700)
                self._atomic_write_text(staged / self.index_path.name, self._index_text({}))
                try:
                    staged.rename(self.root)
                except OSError:
                    # A concurrent initializer may have published its store first.
                    if not self.root.is_dir():
                        raise
                    self._check_directories(create=True)
                else:
                    return
        for directory in (self.mails_dir, self.traces_dir):
            directory.mkdir(mode=0o700, exist_ok=True)

    def _exclusive_lock(self):
        return file_lock(self.lock_path)

    def _initialize_unlocked(self) -> None:
        if not self.index_path.exists():
            mails = self._validated_mails_unlocked()
            self._atomic_write_text(self.index_path, self._index_text(mails))

    def _open_mail_unlocked(self, mail_id: str) -> MemoryMail:
        path = self.mail_path(mail_id)
        if self._check_file(path) is None:
            raise KeyError(f"Memory mail body not found: {mail_id}")
        try:
            mail = self._read_mail_file(path)
        except (OSError, ValueError, RecursionError) as exc:
            raise MemoBoxStoreError(f"Invalid memory mail {path}: {exc}") from exc
        if mail.id != mail_id:
            raise MemoBoxStoreError(
                f"Memory mail id does not match filename: {path} contains {mail.id!r}"
            )
        return mail

    def _validated_mails_unlocked(self) -> dict[str, MemoryMail]:
        mails, issues, _ = self._scan_mails_unlocked()
        if issues:
            raise MemoBoxStoreError(
                f"Cannot update store while mail bodies are invalid; "
                f"run 'memobox verify': {issues[0]['message']}"
            )
        return mails

    def _index_text(self, mails: dict[str, MemoryMail]) -> str:
        ordered = sorted(mails.values(), key=lambda item: (item.updated_at, item.id), reverse=True)
        return self._json_text([mail.to_index_entry().to_dict() for mail in ordered])

    def _apply_unlocked(
        self, mails: dict[str, MemoryMail], changes: dict[Path, str | None]
    ) -> None:
        """Preflight every destination, publish the index last, undo ordinary I/O failures."""
        changes[self.index_path] = self._index_text(mails)
        previous: dict[Path, tuple[bytes, int] | None] = {}
        for path in changes:
            mode = self._check_file(path)
            previous[path] = (path.read_bytes(), mode) if mode is not None else None
        attempted = []
        try:
            for path, text in changes.items():
                # Directory fsync can fail after a successful rename or unlink.
                attempted.append(path)
                if text is not None:
                    self._atomic_write_text(path, text)
                elif previous[path] is not None:
                    path.unlink()
                    fsync_directory(path.parent)
        except (OSError, ValueError) as exc:
            failed = []
            for path in reversed(attempted):
                old = previous[path]
                try:
                    if old is None:
                        path.unlink(missing_ok=True)
                    else:
                        data, mode = old
                        if not path.exists() or path.read_bytes() != data:
                            atomic_write(path, data, mode=mode)
                except OSError:
                    failed.append(str(path))
            if failed:
                raise MemoBoxStoreError(
                    f"Rollback incomplete for {', '.join(failed)}. Run 'memobox verify'."
                ) from exc
            raise

    def _scan_mails_unlocked(
        self,
    ) -> tuple[dict[str, MemoryMail], list[dict[str, Any]], int]:
        mails: dict[str, MemoryMail] = {}
        issues: list[dict[str, Any]] = []
        paths = sorted(p for p in self.mails_dir.iterdir() if p.match("*.json"))
        for path in paths:
            mail_id = path.stem
            if path.is_symlink():
                issues.append(
                    self._issue("mail_symlink", path, "Memory mail body must not be a symlink")
                )
                continue
            try:
                validate_mail_id(mail_id)
            except ValueError as exc:
                issues.append(self._issue("invalid_mail_filename", path, str(exc)))
                continue
            try:
                mail = self._read_mail_file(path)
            except (OSError, ValueError, RecursionError) as exc:
                issues.append(self._issue("invalid_mail", path, f"Invalid memory mail: {exc}"))
                continue
            if mail.id != mail_id:
                issues.append(
                    self._issue(
                        "mail_id_mismatch",
                        path,
                        f"Body id {mail.id!r} does not match filename id {mail_id!r}",
                        mail_id=mail_id,
                    )
                )
                continue
            mails[mail.id] = mail
        return mails, issues, len(paths)

    def _scan_index_unlocked(
        self,
    ) -> tuple[dict[str, IndexEntry], list[dict[str, Any]], int]:
        entries: dict[str, IndexEntry] = {}
        issues: list[dict[str, Any]] = []
        if self.index_path.is_symlink():
            return (
                {},
                [self._issue("index_symlink", self.index_path, "Index must not be a symlink")],
                0,
            )
        if not self.index_path.exists():
            return {}, [self._issue("missing_index", self.index_path, "Index file is missing")], 0
        try:
            data = self._read_json(self.index_path)
        except (OSError, ValueError, RecursionError) as exc:
            return (
                {},
                [self._issue("invalid_index", self.index_path, f"Invalid JSON index: {exc}")],
                0,
            )
        if not isinstance(data, list):
            return (
                {},
                [self._issue("invalid_index", self.index_path, "Index must be a JSON array")],
                0,
            )
        for position, item in enumerate(data):
            if not isinstance(item, dict):
                issues.append(
                    self._issue(
                        "invalid_index_entry",
                        self.index_path,
                        f"Index entry {position} must be a JSON object",
                        position=position,
                    )
                )
                continue
            try:
                entry = IndexEntry.from_dict(item)
                validate_mail_id(entry.id)
            except (KeyError, TypeError, ValueError) as exc:
                issues.append(
                    self._issue(
                        "invalid_index_entry",
                        self.index_path,
                        f"Invalid index entry {position}: {exc}",
                        position=position,
                    )
                )
                continue
            if entry.id in entries:
                issues.append(
                    self._issue(
                        "duplicate_index_id",
                        self.index_path,
                        f"Duplicate index id {entry.id!r}",
                        mail_id=entry.id,
                        position=position,
                    )
                )
                continue
            entries[entry.id] = entry
        return entries, issues, len(data)

    def _scan_traces_unlocked(self, valid_mail_ids: set[str]) -> tuple[list[dict[str, Any]], int]:
        issues: list[dict[str, Any]] = []
        if not self.traces_dir.exists():
            return [], 0
        paths = sorted(p for p in self.traces_dir.iterdir() if p.match("*.jsonl"))
        for path in paths:
            mail_id = path.stem
            if path.is_symlink():
                issues.append(self._issue("trace_symlink", path, "Raw trace must not be a symlink"))
                continue
            try:
                validate_mail_id(mail_id)
            except ValueError as exc:
                issues.append(self._issue("invalid_trace_filename", path, str(exc)))
                continue
            if mail_id not in valid_mail_ids:
                issues.append(
                    self._issue(
                        "orphan_trace",
                        path,
                        f"Raw trace has no valid memory mail body for {mail_id!r}",
                        mail_id=mail_id,
                    )
                )
            try:
                for _ in self._trace_events(path):
                    pass
            except (_InvalidTrace, OSError) as exc:
                line = exc.line if isinstance(exc, _InvalidTrace) else 0
                issues.append(
                    self._issue("invalid_trace", path, str(exc), mail_id=mail_id, line=line)
                )
        return issues, len(paths)

    def _trace_events(self, path: Path) -> Iterable[dict[str, Any]]:
        if not path.is_file():
            raise OSError(f"Expected regular raw trace file: {path}")
        with path.open("rb") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    event = load_json(line.decode("utf-8"))
                    if not isinstance(event, dict):
                        raise JSONSchemaError("trace event must be a JSON object")
                except (ValueError, RecursionError) as exc:
                    raise _InvalidTrace(path, number, exc) from exc
                yield event

    def _verify_unlocked(self) -> dict[str, Any]:
        mails, mail_issues, mail_file_count = self._scan_mails_unlocked()
        index, index_issues, index_entry_count = self._scan_index_unlocked()
        trace_issues, trace_file_count = self._scan_traces_unlocked(set(mails))
        issues = [*mail_issues, *index_issues]

        for mail_id, mail in sorted(mails.items()):
            for old_id in mail.supersedes:
                if old_id == mail_id:
                    code = "self_supersession"
                elif old_id not in mails:
                    code = "missing_superseded_mail"
                elif mails[old_id].status not in ("stale", "archived"):
                    code = "superseded_mail_active"
                else:
                    continue
                issues.append(
                    self._issue(
                        code,
                        self.mail_path(mail_id),
                        f"Invalid supersession: {mail_id} -> {old_id}",
                        mail_id=mail_id,
                        superseded_id=old_id,
                    )
                )
            entry = index.get(mail_id)
            if entry is None:
                issues.append(
                    self._issue(
                        "missing_index_entry",
                        self.index_path,
                        f"Valid memory mail {mail_id!r} is missing from index",
                        mail_id=mail_id,
                    )
                )
            elif entry.to_dict() != mail.to_index_entry().to_dict():
                issues.append(
                    self._issue(
                        "stale_index_entry",
                        self.index_path,
                        f"Index entry for {mail_id!r} does not match its memory mail body",
                        mail_id=mail_id,
                    )
                )
        for mail_id in sorted(set(index) - set(mails)):
            issues.append(
                self._issue(
                    "dangling_index_entry",
                    self.index_path,
                    f"Index entry {mail_id!r} has no valid memory mail body",
                    mail_id=mail_id,
                )
            )
        issues.extend(trace_issues)

        return {
            "ok": not issues,
            "root": str(self.root),
            "mail_files": mail_file_count,
            "valid_mails": len(mails),
            "index_entries": index_entry_count,
            "valid_index_entries": len(index),
            "trace_files": trace_file_count,
            "issues": issues,
        }

    def _read_mail_file(self, path: Path) -> MemoryMail:
        data = self._read_json(path)
        if not isinstance(data, dict):
            raise JSONSchemaError("Memory mail must be a JSON object")
        return MemoryMail.from_dict(data)

    def _read_json(self, path: Path) -> Any:
        if not path.is_file():
            raise OSError(f"Expected regular JSON file: {path}")
        return load_json(path.read_text(encoding="utf-8"))

    def _json_text(self, data: Any) -> str:
        return (
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

    def _serialize_raw_trace(self, raw_trace: Iterable[dict[str, Any] | str]) -> str:
        if isinstance(raw_trace, (str, bytes, bytearray, Mapping)):
            raise TypeError("Raw trace must be an iterable of events, not a single value")
        lines: list[str] = []
        for event in raw_trace:
            if isinstance(event, str):
                payload: dict[str, Any] = {"text": event}
            elif isinstance(event, dict):
                payload = event
            else:
                raise TypeError("Raw trace events must be dictionaries or strings")
            lines.append(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
        return "".join(f"{line}\n" for line in lines)

    def _atomic_write_text(self, path: Path, payload: str) -> None:
        atomic_write(path, payload.encode("utf-8"))

    def _issue(
        self,
        code: str,
        path: Path,
        message: str,
        **details: Any,
    ) -> dict[str, Any]:
        display_path = str(path.relative_to(self.root))
        return {"code": code, "path": display_path, "message": message, **details}
