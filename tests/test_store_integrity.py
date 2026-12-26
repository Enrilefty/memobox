from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from memobox.models import IndexEntry, MemoryMail
from memobox.store import JsonMemoBoxStore, MemoBoxStoreError, validate_mail_id


@pytest.fixture
def store(tmp_path):
    result = JsonMemoBoxStore(tmp_path / "store")
    result.add_mail(MemoryMail("one", "Title", "Summary"), ["first"])
    return result


def snapshot(root):
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def codes(store):
    return {issue["code"] for issue in store.verify()["issues"]}


@pytest.mark.parametrize("existing_directory", [False, True])
def test_first_add_missing_supersession_leaves_valid_empty_store(tmp_path, existing_directory):
    store = JsonMemoBoxStore(tmp_path / "store")
    if existing_directory:
        store.root.mkdir()
    mail = MemoryMail("", "Title", "Summary", supersedes=["missing"])
    with pytest.raises(KeyError, match="missing"):
        store.add_mail(mail)
    assert mail.id == ""
    assert store.verify()["ok"]
    assert store.list_index() == []


def test_first_add_rolls_back_to_empty_index(tmp_path, monkeypatch):
    store = JsonMemoBoxStore(tmp_path / "store")
    write = store._atomic_write_text

    def fail_after_publish(path, payload):
        write(path, payload)
        if path == store.index_path and json.loads(payload):
            assert store.mail_path("one").exists() and store.trace_path("one").exists()
            raise OSError("failed to sync index")

    monkeypatch.setattr(store, "_atomic_write_text", fail_after_publish)
    with pytest.raises(OSError, match="failed to sync index"):
        store.add_mail(MemoryMail("one", "Title", "Summary"), ["first"])
    assert store.verify()["ok"]
    assert store.list_index() == []
    assert not list(store.mails_dir.iterdir())
    assert not list(store.traces_dir.iterdir())


def test_first_add_initialization_failure_does_not_publish_store(tmp_path, monkeypatch):
    store = JsonMemoBoxStore(tmp_path / "store")
    write = store._atomic_write_text

    def fail_index(path, payload):
        if path.name == "index.json":
            raise OSError("cannot create index")
        write(path, payload)

    monkeypatch.setattr(store, "_atomic_write_text", fail_index)
    with pytest.raises(OSError, match="cannot create index"):
        store.add_mail(MemoryMail("one", "Title", "Summary"))
    assert not list(tmp_path.iterdir())


def test_first_add_preserves_concurrent_initializer(tmp_path, monkeypatch):
    store = JsonMemoBoxStore(tmp_path / "store")
    rename = Path.rename

    def publish_competing_store(staged, root):
        monkeypatch.setattr(Path, "rename", rename)
        JsonMemoBoxStore(root).add_mail(MemoryMail("first", "S", "T"))
        return rename(staged, root)

    monkeypatch.setattr(Path, "rename", publish_competing_store)
    store.add_mail(MemoryMail("second", "S", "T"))
    assert {entry.id for entry in store.list_index()} == {"first", "second"}
    assert store.verify()["ok"]
    assert list(tmp_path.iterdir()) == [store.root]


def test_first_add_propagates_directory_publish_error(tmp_path, monkeypatch):
    store = JsonMemoBoxStore(tmp_path / "store")

    def fail_publish(staged, root):
        raise PermissionError("cannot publish")

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(PermissionError, match="cannot publish"):
        store.add_mail(MemoryMail("one", "Title", "Summary"))
    assert not list(tmp_path.iterdir())


def test_initialize_existing_store_recovers_missing_index(store):
    store.index_path.unlink()
    store.initialize()
    assert store.verify()["ok"]
    assert [entry.id for entry in store.list_index()] == ["one"]


@pytest.mark.skipif(os.name == "nt", reason="symlinks may require privileges")
def test_linked_root_never_written(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    store = JsonMemoBoxStore(tmp_path / "link")
    store.root.symlink_to(target, target_is_directory=True)
    for operation in (store.initialize, store.list_index, store.rebuild_index):
        with pytest.raises(MemoBoxStoreError, match="symlink"):
            operation()
    assert not store.verify()["ok"]
    assert not list(target.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="symlinks may require privileges")
@pytest.mark.parametrize("kind", ["mail", "trace", "index", "lock"])
def test_dangling_links_are_never_replaced(store, kind):
    path = {
        "mail": store.mail_path("one"),
        "trace": store.trace_path("one"),
        "index": store.index_path,
        "lock": store.lock_path,
    }[kind]
    path.unlink()
    path.symlink_to(store.root / "absent")
    operations = {
        "mail": [lambda: store.open_mail("one"), lambda: store.delete_mail("one")],
        "trace": [
            lambda: store.open_raw_trace("one"),
            lambda: store.write_raw_trace("one", []),
            lambda: store.delete_mail("one"),
        ],
        "index": [store.initialize, store.list_index, store.rebuild_index],
        "lock": [store.initialize, store.list_index],
    }
    for operation in operations[kind]:
        with pytest.raises(MemoBoxStoreError, match="symlink"):
            operation()
    assert not store.verify()["ok"]
    assert path.is_symlink()


def test_delete_checks_every_body_before_removing_data(store):
    broken = store.mail_path("broken")
    broken.write_bytes(b"{")
    before = snapshot(store.root)
    with pytest.raises(MemoBoxStoreError):
        store.delete_mail("one")
    assert snapshot(store.root) == before
    broken.unlink()
    store.delete_mail("one")
    assert store.list_index() == []
    assert not store.trace_path("one").exists()
    assert store.verify()["ok"]
    with pytest.raises(KeyError):
        store.delete_mail("one")


@pytest.mark.parametrize("orphan_trace", [False, True])
def test_add_refuses_existing_id_or_unowned_trace(store, orphan_trace):
    if orphan_trace:
        store.mail_path("one").unlink()
    before = snapshot(store.root)
    with pytest.raises(MemoBoxStoreError):
        store.add_mail(MemoryMail("one", "changed", "changed"))
    assert snapshot(store.root) == before


@pytest.mark.parametrize("model", [MemoryMail, IndexEntry])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", 123),
        ("subject", None),
        ("summary", {}),
        ("project", False),
        ("schema_version", True),
        ("schema_version", "2"),
        ("tags", "urgent"),
        ("participants", [1]),
        ("created_at", ""),
        ("updated_at", ""),
        ("updated_at", "yesterday"),
        ("created_at", "2026-12-01T01:00:00"),
        ("supersedes", ["../other"]),
        ("status", []),
        ("importance", "bad"),
        ("valid_until", 5),
        ("last_verified_at", False),
    ],
)
def test_strict_metadata(model, field, value):
    data = model("one", "Title", "Summary").to_dict()
    with pytest.raises(ValueError):
        model.from_dict(data | {field: value})


@pytest.mark.parametrize("model", [MemoryMail, IndexEntry])
def test_empty_optional_dates_are_omitted(model):
    data = model("one", "Title", "Summary").to_dict()
    restored = model.from_dict(data | {"last_verified_at": "", "valid_until": ""})
    assert restored.last_verified_at is None and restored.valid_until is None
    assert restored.to_dict() == data


@pytest.mark.parametrize("field", ["created_at", "updated_at"])
def test_add_defaults_empty_timestamp_only_for_callers(tmp_path, monkeypatch, field):
    store = JsonMemoBoxStore(tmp_path / "store")
    now = "2026-11-12T13:14:15+00:00"
    monkeypatch.setattr("memobox.store.utc_now_iso", lambda: now)
    mail = MemoryMail("one", "Title", "Summary", **{field: ""})
    store.add_mail(mail)
    assert getattr(mail, field) == now
    assert store.open_mail("one") == mail
    assert store.verify()["ok"]


@pytest.mark.parametrize("field", ["created_at", "updated_at"])
def test_missing_timestamp_cannot_drift_on_rebuild(store, field):
    data = store.open_mail("one").to_dict()
    del data[field]
    store.mail_path("one").write_text(json.dumps(data), encoding="utf-8")
    assert not store.rebuild_index()["rebuilt"]
    assert "invalid_mail" in codes(store)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("decisions", "yes"),
        ("risks", [None]),
        ("context", 0),
        ("next_actions", {}),
        ("artifacts", ["file"]),
        ("artifacts", [{"kind": "file", "uri": None}]),
        ("source_refs", {}),
        ("source_refs", [{"kind": 1, "ref": "a"}]),
    ],
)
def test_strict_body(field, value):
    data = MemoryMail("one", "Title", "Summary").to_dict()
    with pytest.raises(ValueError):
        MemoryMail.from_dict(data | {field: value})


def test_verify_checks_supersession_links(store):
    store.add_mail(MemoryMail("two", "Title", "Summary"))
    data = store.open_mail("two").to_dict()
    data["supersedes"] = ["one", "missing", "two"]
    store.mail_path("two").write_text(json.dumps(data), encoding="utf-8")
    assert {"missing_superseded_mail", "self_supersession", "superseded_mail_active"} <= codes(
        store
    )


def test_missing_store_is_not_created(tmp_path):
    store = JsonMemoBoxStore(tmp_path / "absent")
    assert "missing_store" in codes(store)
    for operation in (
        store.list_index,
        lambda: store.open_mail("x"),
        lambda: store.update_status("x", "pinned"),
        store.rebuild_index,
    ):
        with pytest.raises((KeyError, MemoBoxStoreError)):
            operation()
    assert not store.root.exists()


def test_missing_store_trace_matches_list_error(tmp_path):
    store = JsonMemoBoxStore(tmp_path / "absent")
    with pytest.raises(MemoBoxStoreError, match="Missing store directory") as missing:
        store.list_index()
    with pytest.raises(MemoBoxStoreError) as trace:
        store.open_raw_trace("one")
    assert str(trace.value) == str(missing.value)
    assert not store.root.exists()


def test_read_only_without_lock_or_index_repair(store):
    store.lock_path.unlink()
    before = snapshot(store.root)
    assert store.verify()["ok"]
    assert store.open_mail("one").id == store.list_index()[0].id
    assert store.open_raw_trace("one") == [{"text": "first"}]
    assert snapshot(store.root) == before
    store.index_path.unlink()
    assert "missing_index" in codes(store)
    with pytest.raises(MemoBoxStoreError):
        store.list_index()
    assert not store.index_path.exists()
    assert store.rebuild_index()["ok"]


@pytest.mark.parametrize("raw", ["hello", b"hello", {"event": "done"}])
def test_reject_bare_trace(store, raw):
    with pytest.raises(TypeError):
        store.write_raw_trace("one", raw)
    assert store.open_raw_trace("one") == [{"text": "first"}]


@pytest.mark.parametrize(
    "payload", [b'{"v":NaN}', b'{"v":Infinity}', b'{"v":1e999}', b"[]", b"{", b"\xff"]
)
def test_bad_trace_is_reported_consistently(store, payload):
    store.trace_path("one").write_bytes(b"\n" + payload)
    (issue,) = store.verify()["issues"]
    assert issue["code"] == "invalid_trace"
    assert issue["line"] == 2
    with pytest.raises(MemoBoxStoreError):
        store.open_raw_trace("one")


@pytest.mark.parametrize("name", ["CON", "nul", "prn.txt", "AuX", "COM1", "lpt9.test"])
def test_reject_device_stems(name):
    with pytest.raises(ValueError):
        validate_mail_id(name)


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
def test_modes_are_private_and_preserved(store):
    for path in (store.mail_path("one"), store.index_path):
        path.chmod(0o600)
    store.update_status("one", "pinned")
    for path in (store.mail_path("one"), store.index_path, store.trace_path("one")):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    for directory in (store.root, store.mails_dir, store.traces_dir):
        assert not directory.stat().st_mode & 0o077


@pytest.mark.parametrize("bad", [b"{", b"\xff", b"[]", b'{"artifacts":["bad"]}'])
def test_open_mail_wraps_corruption(store, bad):
    store.mail_path("one").write_bytes(bad)
    with pytest.raises(MemoBoxStoreError):
        store.open_mail("one")


def test_failed_add_leaves_caller_unchanged(store):
    mail = MemoryMail("", "Title", "Summary", supersedes=["missing", "missing"])
    before = mail.to_dict()
    with pytest.raises(KeyError):
        store.add_mail(mail)
    assert mail.to_dict() == before


def test_lock_acquisition_does_not_write_before_success(tmp_path, monkeypatch):
    store = JsonMemoBoxStore(tmp_path / "store")

    def fail(fd, read_only):
        raise PermissionError

    monkeypatch.setattr("memobox._files._lock_file", fail)
    with pytest.raises(PermissionError):
        store.initialize()
    assert store.lock_path.read_bytes() == b""


def test_rollback_on_late_write_failure(store, monkeypatch):
    store.add_mail(MemoryMail("two", "Title", "Summary"))
    before = snapshot(store.root)
    original = store._atomic_write_text

    def fail_index(path, payload):
        if path == store.index_path:
            raise OSError("index unavailable")
        original(path, payload)

    monkeypatch.setattr(store, "_atomic_write_text", fail_index)
    with pytest.raises(OSError, match="index unavailable"):
        store.merge_mails(["one", "two"], lambda mails: MemoryMail("merged", "S", "T"))
    assert snapshot(store.root) == before
    with pytest.raises(OSError, match="index unavailable"):
        store.delete_mail("one")
    assert snapshot(store.root) == before


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
def test_delete_rollback_restores_each_file_mode(store, monkeypatch):
    modes = {store.mail_path("one"): 0o644, store.trace_path("one"): 0o640}
    for path, mode in modes.items():
        path.chmod(mode)
    before = snapshot(store.root)

    def fail_index(path, payload):
        assert path == store.index_path
        assert all(not deleted.exists() for deleted in modes)
        raise OSError("index unavailable")

    monkeypatch.setattr(store, "_atomic_write_text", fail_index)
    with pytest.raises(OSError, match="index unavailable"):
        store.delete_mail("one")
    assert snapshot(store.root) == before
    assert {p: stat.S_IMODE(p.stat().st_mode) for p in modes} == modes


def test_merge_reads_and_archives_under_one_lock(store, monkeypatch):
    from contextlib import contextmanager

    store.add_mail(MemoryMail("two", "Title", "Summary"))
    original = store._exclusive_lock
    stages = []

    @contextmanager
    def tracking_lock():
        with original():
            stages.append("start")
            yield
            stages.append("end")

    def build(mails):
        stages.append([mail.id for mail in mails])
        return MemoryMail("merged", "Subject", "Summary")

    monkeypatch.setattr(store, "_exclusive_lock", tracking_lock)
    store.merge_mails(["one", "two"], build)
    assert stages == ["start", ["one", "two"], "end"]
    assert store.verify()["ok"]


def test_scan_bad_filenames_and_orphans(store):
    (store.mails_dir / "bad name.json").touch()
    (store.traces_dir / "bad name.jsonl").touch()
    store.trace_path("orphan").touch()
    assert {"invalid_mail_filename", "invalid_trace_filename", "orphan_trace"} <= codes(store)


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        (b"{}", "invalid_index"),
        (b"[false]", "invalid_index_entry"),
        (b"[{}]", "invalid_index_entry"),
        (b"[Infinity]", "invalid_index"),
    ],
)
def test_bad_index_entries(store, bad, code):
    store.index_path.write_bytes(bad)
    with pytest.raises(MemoBoxStoreError):
        store.list_index()
    assert code in codes(store)


def test_duplicate_index_entry(store):
    entry = store.get_index_entry("one").to_dict()
    store.index_path.write_text(json.dumps([entry, entry]), encoding="utf-8")
    assert "duplicate_index_id" in codes(store)
    assert store.rebuild_index()["ok"]
    with pytest.raises(KeyError):
        store.get_index_entry("two")


def test_update_trace_and_delete_without_trace(store):
    store.trace_path("one").unlink()
    store.traces_dir.rmdir()
    assert store.verify()["ok"]
    store.write_raw_trace("one", ({"n": i} for i in range(2)))
    assert store.open_raw_trace("one") == [{"n": 0}, {"n": 1}]
    store.trace_path("one").unlink()
    store.delete_mail("one")
    assert store.verify()["ok"]


def test_superseded_mail_can_be_archived_but_not_silently_removed(store):
    store.add_mail(MemoryMail("two", "Title", "Summary", supersedes=["one"]))
    assert store.verify()["ok"]
    store.update_status("one", "archived")
    assert store.verify()["ok"]
    with pytest.raises(MemoBoxStoreError, match="referenced"):
        store.delete_mail("one")


def test_non_directory_and_non_file_rejected(store):
    store.trace_path("one").unlink()
    store.trace_path("one").mkdir()
    with pytest.raises(MemoBoxStoreError):
        store.delete_mail("one")
    with pytest.raises(MemoBoxStoreError):
        JsonMemoBoxStore(store.index_path).initialize()


def test_file_check_uses_one_snapshot_even_if_unlinked(tmp_path, monkeypatch):
    from types import SimpleNamespace

    path = tmp_path / "disappearing"
    path.touch()
    calls = []

    def unlink_after_stat(candidate):
        calls.append(candidate)
        info = os.lstat(candidate)
        path.unlink()
        return info

    with monkeypatch.context() as patch:
        patch.setattr("memobox.store.os", SimpleNamespace(lstat=unlink_after_stat))
        assert JsonMemoBoxStore._check_file(path) is not None
    assert calls == [path]
    assert JsonMemoBoxStore._check_file(path) is None


@pytest.mark.parametrize("read_only", [False, True])
def test_posix_lock_mode_and_unlock(tmp_path, monkeypatch, read_only):
    from types import SimpleNamespace

    from memobox import _files

    path = tmp_path / "lock"
    path.touch()
    modes = []
    posix = SimpleNamespace(
        flock=lambda fd, mode: modes.append(mode), LOCK_SH=1, LOCK_EX=2, LOCK_UN=8
    )
    monkeypatch.setattr(_files, "fcntl", posix)
    with _files.file_lock(path, read_only=read_only):
        assert modes == [posix.LOCK_SH if read_only else posix.LOCK_EX]
    assert modes[-1] == posix.LOCK_UN


def test_windows_lock_retries_contention_and_unlocks(tmp_path, monkeypatch):
    import errno
    from types import SimpleNamespace

    from memobox import _files

    calls = []

    def locking(fd, mode, size):
        calls.append((mode, size))
        if len(calls) == 1:
            raise OSError(errno.EACCES, "busy")

    monkeypatch.setattr(_files, "fcntl", None)
    monkeypatch.setattr(
        _files, "msvcrt", SimpleNamespace(locking=locking, LK_NBLCK=1, LK_UNLCK=2), raising=False
    )
    monkeypatch.setattr(_files.time, "sleep", lambda seconds: None)
    path = tmp_path / "lock"
    with _files.file_lock(path):
        assert path.stat().st_size == 0
    assert calls == [(1, 1), (1, 1), (2, 1)]
    monkeypatch.setattr(_files, "LOCK_TIMEOUT_SECONDS", 0)
    calls.clear()
    with pytest.raises(TimeoutError):
        with _files.file_lock(path):
            pytest.fail("acquired busy lock")


def test_rollback_after_replace_before_directory_sync(store, monkeypatch):
    from memobox import _files

    original = _files.fsync_directory

    def fail_index_sync(path):
        if path == store.root:
            monkeypatch.setattr(_files, "fsync_directory", original)
            raise OSError("sync failed")
        original(path)

    before = snapshot(store.root)
    monkeypatch.setattr(_files, "fsync_directory", fail_index_sync)
    with pytest.raises(OSError, match="sync failed"):
        store.update_status("one", "pinned")
    assert snapshot(store.root) == before
    assert store.verify()["ok"]


def test_successful_add_still_populates_caller(store):
    original = MemoryMail("", "Title", "Summary", supersedes=["one", "one"])
    assert store.add_mail(original) is original
    assert original.id and original.supersedes == ["one"]
    assert original.source_refs[0].ref == "one"
    assert original == store.open_mail(original.id)


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
def test_read_only_store_preserves_metadata(store):
    paths = [store.root, *store.root.rglob("*")]
    modes = {p: p.stat().st_mode for p in paths}
    try:
        for path in paths:
            path.chmod(0o555 if path.is_dir() else 0o444)
        before = {p: p.stat().st_mtime_ns for p in paths}
        assert store.verify()["ok"]
        assert store.list_index()[0].id == "one"
        assert store.open_mail("one").summary == "Summary"
        assert store.open_raw_trace("one") == [{"text": "first"}]
        assert before == {p: p.stat().st_mtime_ns for p in paths}
    finally:
        for path, mode in modes.items():
            path.chmod(mode)


def test_lock_failures_are_not_retried_indiscriminately(tmp_path, monkeypatch):
    import errno
    from unittest.mock import Mock

    from memobox import _files

    with pytest.raises(FileNotFoundError):
        with _files.file_lock(tmp_path / "missing" / "lock"):
            pytest.fail("acquired nonexistent lock")

    windows = Mock()
    windows.locking.side_effect = OSError(errno.EINVAL, "invalid")
    monkeypatch.setattr(_files, "fcntl", None)
    monkeypatch.setattr(_files, "msvcrt", windows, raising=False)
    with pytest.raises(OSError, match="invalid"):
        with _files.file_lock(tmp_path / "lock"):
            pytest.fail("acquired invalid lock")
    windows.locking.assert_called_once()
