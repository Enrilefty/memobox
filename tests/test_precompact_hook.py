from __future__ import annotations

import json
from pathlib import Path

import pytest

from memobox.hooks import precompact_snapshot as hook
from memobox.hooks.precompact_snapshot import main as precompact_main
from memobox.store import JsonMemoBoxStore


@pytest.fixture(autouse=True)
def isolated_hook(monkeypatch):
    for name in ("DISABLED", "INIT", "INCLUDE_PAYLOAD"):
        monkeypatch.delenv("MEMOBOX_PRECOMPACT_" + name, raising=False)
    from unittest.mock import MagicMock

    monkeypatch.setattr(hook.subprocess, "Popen", MagicMock(side_effect=FileNotFoundError))


def test_precompact_hook_skips_missing_store(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    assert precompact_main(["--store", ".memobox", "--trigger", "auto"], stdin_text='{"trigger":"auto"}') == 0

    assert not (tmp_path / ".memobox").exists()


def test_precompact_hook_writes_metadata_only_checkpoint_by_default(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    store = JsonMemoBoxStore(tmp_path / ".memobox")
    store.initialize()
    payload = {
        "trigger": "auto",
        "thread_id": "thread-123",
        "api_key": "sk-secret",
        "nested": {"token": "secret-token"},
    }

    assert precompact_main(["--store", ".memobox"], stdin_text=json.dumps(payload)) == 0

    entries = store.list_index()
    assert len(entries) == 1
    entry = entries[0]
    assert entry.subject == "Codex pre-compact checkpoint (auto)"
    assert entry.status == "needs_review"
    assert {"codex", "precompact", "context", "checkpoint"}.issubset(set(entry.tags))

    mail = store.open_mail(entry.id)
    assert mail.role == "codex-hook"
    assert mail.project == tmp_path.name
    assert any("Full transcript capture is not guaranteed" in risk for risk in mail.risks)

    trace = store.open_raw_trace(entry.id)
    assert trace[0]["payload_metadata"] == {"thread_id": "thread-123", "trigger": "auto"}
    assert "payload" not in trace[0]


def test_precompact_full_payload_requires_opt_in_and_is_redacted(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MEMOBOX_PRECOMPACT_INCLUDE_PAYLOAD", "1")
    store = JsonMemoBoxStore(tmp_path / ".memobox")
    store.initialize()
    payload = {
        "trigger": "auto",
        "api_key": "sk-secret",
        "nested": {"token": "secret-token"},
    }

    assert precompact_main(["--store", ".memobox"], stdin_text=json.dumps(payload)) == 0

    trace = store.open_raw_trace(store.list_index()[0].id)
    assert trace[0]["payload"]["api_key"] == "[REDACTED]"
    assert trace[0]["payload"]["nested"]["token"] == "[REDACTED]"


def test_precompact_hook_can_be_disabled_for_sensitive_work(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MEMOBOX_PRECOMPACT_DISABLED", "1")
    store = JsonMemoBoxStore(tmp_path / ".memobox")
    store.initialize()

    assert precompact_main(["--store", ".memobox"], stdin_text='{"trigger":"auto"}') == 0

    assert store.list_index() == []


def test_plugin_bundles_precompact_hook_config() -> None:
    hook_config = json.loads(Path("hooks/hooks.json").read_text(encoding="utf-8"))

    group = hook_config["hooks"]["PreCompact"][0]
    assert group["matcher"] == "auto"
    assert "memobox-precompact-snapshot" in group["hooks"][0]["command"]


def test_hook_redacts_extracted_fields_and_headers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MEMOBOX_PRECOMPACT_INCLUDE_PAYLOAD", "1")
    payload = {
        "reason": "auto token=HIDDEN_REASON",
        "repo": "myrepo password=HIDDEN_REPO",
        "session_id": "sid api_key=HIDDEN_SESSION",
        "lines": [
            "Authorization: Bearer HIDDEN_BEARER",
            "Cookie: sid=abc; csrf=HIDDEN_COOKIE",
            "https://user:HIDDEN_PASSWORD@host/path",
            "Authorization: Basic HIDDEN_BASIC",
        ],
    }
    assert precompact_main(["--init", "--store", "store"], json.dumps(payload)) == 0
    for path in Path("store").rglob("*.json*"):
        assert "HIDDEN" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "payload",
    ['{"v":NaN}', "[" * 1200 + "]" * 1200, "a" * (1024**2 + 1)],
    ids=["nan", "deep", "long"],
)
def test_invalid_or_excessive_input_is_skipped(tmp_path, monkeypatch, payload, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MEMOBOX_PRECOMPACT_INCLUDE_PAYLOAD", "1")
    assert precompact_main(["--init", "--store", "store"], payload) == 0
    assert not Path("store").exists()
    assert "skipped" in capsys.readouterr().err


def test_corrupt_store_is_nonfatal(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    store = JsonMemoBoxStore(tmp_path / "store")
    store.initialize()
    store.mail_path("bad").write_bytes(b"{")
    assert precompact_main(["--store", "store"], "{}") == 0
    assert "skipped" in capsys.readouterr().err


@pytest.mark.parametrize(
    "value",
    [
        "bearer HIDDEN",
        "Basic sk-proj-HIDDEN123",
        "Basic ghp_HIDDEN123",
        "API_KEY='a HIDDEN value'",
        "access_token=HIDDEN",
        "refreshToken=HIDDEN",
        "AWS_SECRET_ACCESS_KEY=HIDDEN",
        "SECRET_KEY=HIDDEN",
        "PRIVATE_KEY=HIDDEN",
        "privateKey=HIDDEN",
        "authToken=HIDDEN",
        "clientSecret=HIDDEN",
        "dbPassword=HIDDEN",
        "OPENAI_API_KEY_PROD=HIDDEN",
        "clientSecretValue: HIDDEN",
        'prefix "app-private-key-prod": "HIDDEN"',
        "sk-proj-HIDDEN123",
        "ghp_HIDDEN123",
        "AKIAHIDDEN1234567890",
        "-----BEGIN OPENSSH PRIVATE KEY-----\nHIDDEN\n-----END OPENSSH PRIVATE KEY-----",
        "Authorization: Digest user=alice, password=HIDDEN",
        "Set-Cookie: a=HIDDEN; b=HIDDEN",
        "https://user:HIDDEN@host.tld/path",
        "https://HIDDEN@host.tld/path",
        '{"password": "HIDDEN"}',
    ],
)
def test_redact_embedded_credentials(value):
    assert "HIDDEN" not in hook.sanitize(value)


def test_standalone_basic_credentials():
    assert hook.redact("Basic dXNlcjpwYXNzIQ==") == "[REDACTED]"


@pytest.mark.parametrize(
    "text",
    [
        "Basic setup instructions",
        "This is a basic test case.",
        "basic auth is disabled here",
        "Added basic validation for CLI args",
        "Basic Overview",
        "basic app",
        "/work/basic setup/config.json",
        r"C:\work\basic test\files",
        '?? "basic test.txt"',
        "Basic bmFtZQ==",  # Base64 text without a colon
    ],
)
def test_redaction_preserves_ordinary_basic_text(text):
    assert hook.redact(text) == text


@pytest.mark.parametrize(
    "credential",
    [
        "Basic dTpw",  # u:p
        "basic dXNlcjpwYXNz",  # user:pass
        "BASIC\tYWxpY2U6cMOlc3M=",  # alice:påss
        "Basic ZGVtbzpvbmU6dHdv",  # demo:one:two
    ],
)
def test_redaction_replaces_only_basic_credentials(credential):
    assert hook.redact(f"basic test, {credential}.") == "basic test, [REDACTED]."
    assert hook.redact(f"basic {credential}") == "basic [REDACTED]"


def test_basic_project_and_git_status_survive_checkpoint(tmp_path, monkeypatch):
    workspace = tmp_path / "basic setup"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    status = '?? "basic test.txt"'
    monkeypatch.setattr(hook, "git_snapshot", lambda cwd: {"status": status})
    assert precompact_main(["--init", "--store", "store"], '{"repo":"basic app"}') == 0
    store = JsonMemoBoxStore("store")
    (entry,) = store.list_index()
    assert entry.project == "basic app"
    mail = store.open_mail(entry.id)
    assert mail.summary.endswith("in basic app.")
    assert mail.workspace == str(Path.cwd())
    assert status in mail.context
    assert store.open_raw_trace(entry.id)[0]["git"]["status"] == status


@pytest.mark.parametrize(
    "key",
    [
        "GOOGLE_APPLICATION_CREDENTIALS",
        "credentials",
        "secrets",
        "passwords",
        "tokens",
        "api_keys",
        "cookies",
        "clientSecretsFile",
        "PRIVATE_KEYS_PROD",
    ],
)
def test_plural_credential_assignments(key):
    assert hook.redact(f"{key}=/path/to/key.json") == f"{key}=[REDACTED]"
    assert hook.redact(f"{key}: first, second\nnext") == f"{key}=[REDACTED]\nnext"


def test_redaction_keeps_ordinary_words_and_consumes_entire_header():
    prose = "tokenizer: words, secretary: notes, TOKENIZER: active"
    assert hook.redact(prose) == prose
    for header in ("Authorization", "Cookie"):
        text = f"{header}: first part; second=HIDDEN trailing prose\r\nnext line"
        assert hook.redact(text) == f"{header}=[REDACTED]\r\nnext line"


def test_redaction_large_identifiers_are_bounded():
    from time import process_time

    # Long identifiers with many potential matches but no assignment delimiter.
    text = ("secret_" * 75000) + ("x" * 500000)
    start = process_time()
    result = hook.redact(text)
    assert process_time() - start < 5
    assert len(result) == hook.MAX_TEXT_VALUE


def test_compound_credentials_never_reach_checkpoint_files(tmp_path):
    store = JsonMemoBoxStore(tmp_path / "store")
    payload = {
        "reason": "auto SECRET_KEY=HIDDEN_REASON",
        "repo": "repo AWS_SECRET_ACCESS_KEY=HIDDEN_REPO",
        "session_id": "sid authToken=HIDDEN_SESSION",
    }
    assert precompact_main(["--init", "--store", str(store.root)], json.dumps(payload)) == 0
    (entry,) = store.list_index()
    for path in (store.index_path, store.mail_path(entry.id), store.trace_path(entry.id)):
        assert b"HIDDEN" not in path.read_bytes()


@pytest.mark.parametrize("payload", [{}, {"reason": "auto", "repo": "demo"}])
def test_blank_hook_flags_use_payload_or_defaults(tmp_path, monkeypatch, payload):
    monkeypatch.chdir(tmp_path)
    args = ["--init", "--store", "store", "--trigger", "   ", "--project", " \t"]
    assert precompact_main(args, json.dumps(payload)) == 0
    store = JsonMemoBoxStore("store")
    (entry,) = store.list_index()
    trigger = payload.get("reason", "unknown")
    assert entry.subject == f"Codex pre-compact checkpoint ({trigger})"
    assert entry.project == payload.get("repo", tmp_path.name)
    assert store.open_raw_trace(entry.id)[0]["trigger"] == trigger


def test_metadata_only_does_not_expose_payload_or_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMOBOX_PRECOMPACT_INIT", "1")
    monkeypatch.setattr(
        hook,
        "git_snapshot",
        lambda cwd: {
            "head": "abc",
            "branch": "password=HIDDEN",
            "status": "M file\n" * 2000,
        },
    )
    root = tmp_path / "store"
    data = {"thread_id": "id token=HIDDEN", "model": 45, "repo": "x" * 5000, "reason": "a" * 5000}
    assert (
        precompact_main(["--store", str(root), "--trigger", "token=HIDDEN"], json.dumps(data)) == 0
    )
    store = JsonMemoBoxStore(root)
    entry = store.list_index()[0]
    trace = store.open_raw_trace(entry.id)[0]
    assert len(entry.project) <= hook.MAX_METADATA
    assert len(trace["git"]["status"]) <= hook.MAX_TEXT_VALUE
    assert "payload" not in trace
    assert "HIDDEN" not in json.dumps([entry.to_dict(), store.open_mail(entry.id).to_dict(), trace])


def test_invalid_utf8_is_replaced_and_read_is_bounded(tmp_path, monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace

    monkeypatch.setenv("MEMOBOX_PRECOMPACT_INCLUDE_PAYLOAD", "1")
    stream = BytesIO(b'{"trigger":"\xff"}')
    monkeypatch.setattr(hook.sys, "stdin", SimpleNamespace(buffer=stream))
    store = JsonMemoBoxStore(tmp_path / "store")
    assert precompact_main(["--store", str(store.root), "--init"]) == 0
    assert "\ufffd" in store.list_index()[0].subject
    stream = BytesIO(b"x" * (hook.MAX_STDIN_BYTES + 100))
    monkeypatch.setattr(hook.sys, "stdin", SimpleNamespace(buffer=stream))
    assert precompact_main(["--store", str(store.root)]) == 0
    assert stream.tell() == hook.MAX_STDIN_BYTES + 1
    assert len(store.list_index()) == 1


@pytest.mark.parametrize("source", ["argument", "stream", "escaped"])
def test_surrogate_in_text_input_still_writes_checkpoint(tmp_path, monkeypatch, source):
    from io import StringIO

    raw = '{"trigger":"auto\udcff"}'
    if source == "stream":
        monkeypatch.setattr(hook.sys, "stdin", StringIO(raw))
        raw = None
    elif source == "escaped":
        raw = json.dumps({"trigger": "auto\udcff"})
    store = JsonMemoBoxStore(tmp_path / "store")
    args = ["--init", "--store", str(store.root)]
    assert precompact_main(args, raw) == 0
    (entry,) = store.list_index()
    assert entry.subject == "Codex pre-compact checkpoint (auto\ufffd)"
    assert store.open_raw_trace(entry.id)[0]["trigger"] == "auto\ufffd"


def test_hook_skips_non_directory(tmp_path, capsys):
    file = tmp_path / "store"
    file.touch()
    assert precompact_main(["--store", str(file)], "") == 0
    assert "skipped" in capsys.readouterr().err
    assert file.read_bytes() == b""


def test_git_failures_are_optional(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    popen = MagicMock(side_effect=FileNotFoundError)
    monkeypatch.setattr(hook.subprocess, "Popen", popen)
    assert hook.run_git(tmp_path, ["status"]) == ""


def test_git_time_and_output_limits(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    popen = MagicMock()
    process = popen.return_value.__enter__.return_value
    process.stdout.read.side_effect = [b"main\n", b"", b"x" * (hook.MAX_GIT_BYTES + 1)]
    process.wait.side_effect = [0, -1]
    timer = MagicMock()
    monkeypatch.setattr(hook.subprocess, "Popen", popen)
    monkeypatch.setattr(hook, "Timer", timer)
    assert hook.git_snapshot(tmp_path) == {"branch": "main", "head": "", "status": ""}
    timer.assert_called_with(2, process.kill)
    process.stdout.read.assert_called_with(hook.MAX_GIT_BYTES + 1)
    process.kill.assert_called_once()


def test_fallback_payload_formats():
    assert hook.parse_payload(" ") == {}
    assert hook.parse_payload("plain text") == {"text": "plain text", "format": "text"}
    assert hook.parse_payload("[1]") == {"value": [1]}


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_payload_distinguishes_nonfinite_json_from_prose(number):
    text = f"{number} happened during calibration"
    assert hook.parse_payload(text) == {"text": text, "format": "text"}
    for payload in (number, f'{{"score": {number}}}', f"[0, {number}]"):
        with pytest.raises(ValueError, match="Non-finite JSON number"):
            hook.parse_payload(payload)
