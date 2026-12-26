from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal

from memobox._files import JSONSchemaError

MemoryStatus = Literal["inbox", "pinned", "archived", "stale", "needs_review"]
Importance = Literal["low", "normal", "high", "critical"]
SCHEMA_VERSION = 2
VALID_STATUSES = {"inbox", "pinned", "archived", "stale", "needs_review"}
VALID_IMPORTANCE = {"low", "normal", "high", "critical"}
ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAIL_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
DEVICE_STEM = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", re.IGNORECASE)


def validate_mail_id(mail_id: str) -> None:
    if not isinstance(mail_id, str) or not MAIL_ID_PATTERN.fullmatch(mail_id):
        raise ValueError(
            "Memory mail id must be 1-128 ASCII characters, start with an "
            "alphanumeric character, and contain only letters, numbers, '.', '_' or '-'"
        )
    if DEVICE_STEM.fullmatch(mail_id.partition(".")[0]):
        raise ValueError("Memory mail id uses a reserved device name")


def _text(data: dict[str, Any], key: str, *, required: bool = False) -> str:
    if not isinstance(data, dict):
        raise JSONSchemaError("Expected a JSON object")
    value = data.get(key, "")
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f"Invalid string field: {key}")
    return value


def _array(data: dict[str, Any], key: str) -> list[Any]:
    value = data.get(key, [])
    if not isinstance(value, list):
        raise JSONSchemaError(f"{key} must be a JSON array")
    return value


def _strings(data: dict[str, Any], key: str) -> list[str]:
    values = _array(data, key)
    if any(not isinstance(item, str) for item in values):
        raise ValueError(f"{key} must contain only strings")
    return list(values)


def _metadata(data: dict[str, Any]) -> dict[str, Any]:
    fields = {
        key: _text(data, key, required=True)
        for key in ("id", "subject", "summary", "created_at", "updated_at")
    }
    version = data.get("schema_version", SCHEMA_VERSION)
    if type(version) is not int or version not in (1, SCHEMA_VERSION):
        raise ValueError("Unsupported schema_version")
    for key in ("created_at", "updated_at"):
        validate_iso_date_or_datetime(fields[key], key)
        if ISO_DATE_PATTERN.fullmatch(fields[key]):
            raise ValueError(f"{key} must include a time and timezone")
    return {
        **fields,
        "schema_version": version,
        **{key: _text(data, key) for key in ("project", "workspace", "team", "role")},
        **{key: _strings(data, key) for key in ("tags", "participants", "supersedes")},
        "importance": data.get("importance", "normal"),
        "status": data.get("status", "inbox"),
        "confidence": data.get("confidence", 1.0),
        **{
            key: None if data.get(key) == "" else data.get(key)
            for key in ("last_verified_at", "valid_until")
        },
    }


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


@dataclass(slots=True)
class Artifact:
    kind: str
    uri: str
    title: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Artifact:
        return cls(
            kind=_text(data, "kind", required=True),
            uri=_text(data, "uri", required=True),
            title=_text(data, "title"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SourceRef:
    kind: str
    ref: str
    note: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceRef:
        return cls(
            kind=_text(data, "kind", required=True),
            ref=_text(data, "ref", required=True),
            note=_text(data, "note"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class IndexEntry:
    id: str
    subject: str
    summary: str
    schema_version: int = SCHEMA_VERSION
    project: str = ""
    workspace: str = ""
    team: str = ""
    role: str = ""
    tags: list[str] = field(default_factory=list)
    participants: list[str] = field(default_factory=list)
    importance: Importance = "normal"
    status: MemoryStatus = "inbox"
    confidence: float = 1.0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    supersedes: list[str] = field(default_factory=list)
    last_verified_at: str | None = None
    valid_until: str | None = None

    def __post_init__(self) -> None:
        validate_status(self.status)
        validate_importance(self.importance)
        validate_confidence(self.confidence)
        validate_supersedes(self.supersedes)
        validate_iso_date_or_datetime(self.last_verified_at, "last_verified_at")
        validate_iso_date_or_datetime(self.valid_until, "valid_until")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexEntry:
        return cls(**_metadata(data))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        omit_empty_optional_fields(data)
        return data


@dataclass(slots=True)
class MemoryMail:
    id: str
    subject: str
    summary: str
    schema_version: int = SCHEMA_VERSION
    project: str = ""
    workspace: str = ""
    team: str = ""
    role: str = ""
    tags: list[str] = field(default_factory=list)
    participants: list[str] = field(default_factory=list)
    importance: Importance = "normal"
    status: MemoryStatus = "inbox"
    confidence: float = 1.0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    context: str = ""
    decisions: list[str] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    source_refs: list[SourceRef] = field(default_factory=list)
    supersedes: list[str] = field(default_factory=list)
    last_verified_at: str | None = None
    valid_until: str | None = None

    def __post_init__(self) -> None:
        validate_status(self.status)
        validate_importance(self.importance)
        validate_confidence(self.confidence)
        validate_supersedes(self.supersedes)
        validate_iso_date_or_datetime(self.last_verified_at, "last_verified_at")
        validate_iso_date_or_datetime(self.valid_until, "valid_until")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryMail:
        return cls(
            **_metadata(data),
            context=_text(data, "context"),
            decisions=_strings(data, "decisions"),
            artifacts=[Artifact.from_dict(item) for item in _array(data, "artifacts")],
            next_actions=_strings(data, "next_actions"),
            risks=_strings(data, "risks"),
            source_refs=[SourceRef.from_dict(item) for item in _array(data, "source_refs")],
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        omit_empty_optional_fields(data)
        return data

    def to_index_entry(self) -> IndexEntry:
        return IndexEntry(
            id=self.id,
            schema_version=self.schema_version,
            subject=self.subject,
            summary=self.summary,
            project=self.project,
            workspace=self.workspace,
            team=self.team,
            role=self.role,
            tags=list(self.tags),
            participants=list(self.participants),
            importance=self.importance,
            status=self.status,
            confidence=self.confidence,
            created_at=self.created_at,
            updated_at=self.updated_at,
            supersedes=list(self.supersedes),
            last_verified_at=self.last_verified_at,
            valid_until=self.valid_until,
        )


def validate_status(status: str) -> None:
    if not isinstance(status, str) or status not in VALID_STATUSES:
        allowed = ", ".join(sorted(VALID_STATUSES))
        raise ValueError(f"Invalid memory status {status!r}. Expected one of: {allowed}")


def validate_importance(importance: str) -> None:
    if not isinstance(importance, str) or importance not in VALID_IMPORTANCE:
        allowed = ", ".join(sorted(VALID_IMPORTANCE))
        raise ValueError(f"Invalid importance {importance!r}. Expected one of: {allowed}")


def validate_confidence(confidence: float) -> None:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise JSONSchemaError("Confidence must be a finite number between 0.0 and 1.0")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be a finite number between 0.0 and 1.0")


def validate_supersedes(supersedes: list[str]) -> None:
    if not isinstance(supersedes, list):
        raise JSONSchemaError("supersedes must be a list of memory mail ids")
    for mail_id in supersedes:
        try:
            validate_mail_id(mail_id)
        except ValueError as exc:
            raise ValueError(f"Invalid supersedes id: {exc}") from exc


def validate_iso_date_or_datetime(value: str | None, field_name: str) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be an ISO 8601 date or timezone-aware datetime")
    try:
        if ISO_DATE_PATTERN.fullmatch(value):
            date.fromisoformat(value)
            return
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"{field_name} must be an ISO 8601 date or timezone-aware datetime"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} datetime must include a timezone offset or Z suffix")


def omit_empty_optional_fields(data: dict[str, Any]) -> None:
    for field_name in ("supersedes", "last_verified_at", "valid_until"):
        if not data.get(field_name):
            data.pop(field_name, None)
