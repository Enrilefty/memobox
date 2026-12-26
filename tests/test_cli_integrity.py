import json

import pytest

from memobox import Artifact, JsonMemoBoxStore, MemoryMail, SourceRef
from memobox.cli import main, read_raw_trace


@pytest.fixture
def store(tmp_path):
    result = JsonMemoBoxStore(tmp_path / "data")
    for i, project in enumerate(("", "", "other", "other")):
        result.add_mail(
            MemoryMail(
                str(i),
                "Title",
                "Summary",
                project=project,
                context="Body",
                artifacts=[Artifact("file", "README")],
                source_refs=[SourceRef("file", "README")],
            )
        )
    return result


@pytest.mark.parametrize("ids", [["0"], ["0", "0"], ["0", "1", "1"]])
def test_merge_requires_distinct_sources(store, ids):
    args = ["--store", str(store.root), "curate", "merge", *ids, "--subject", "S", "--summary", "T"]
    assert main(args) == 1
    assert len(store.list_index()) == 4
    assert store.open_mail("0").status == "inbox"


def test_merge_deduplicates_and_keeps_sources(store, capsys):
    assert (
        main(
            [
                "--store",
                str(store.root),
                "curate",
                "merge",
                "0",
                "1",
                "--subject",
                "S",
                "--summary",
                "T",
                "--no-archive-sources",
            ]
        )
        == 0
    )
    merged = store.open_mail(capsys.readouterr().out.strip())
    assert merged.artifacts == [Artifact("file", "README")]
    assert len(merged.source_refs) == 3
    assert store.open_mail("0").status == "inbox"


@pytest.mark.parametrize(
    "arguments",
    [
        ["--subject", " "],
        ["--summary", ""],
        ["--artifact", ":"],
        ["--source-ref", "file: "],
        ["--artifact", "empty"],
        ["--source-ref", "empty"],
    ],
)
def test_cli_rejects_empty_fields(tmp_path, arguments):
    root = tmp_path / "missing"
    assert (
        main(["--store", str(root), "write", "--subject", "S", "--summary", "T", *arguments]) != 0
    )
    assert not root.exists()


def test_body_options_are_exclusive(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--store",
                str(tmp_path),
                "write",
                "--subject",
                "S",
                "--summary",
                "T",
                "--body",
                "ignored",
                "--body-file",
                __file__,
            ]
        )
    assert exc.value.code == 2


def test_failed_first_write_leaves_verifiable_empty_store(tmp_path, capsys):
    args = ["--store", str(tmp_path / "store")]
    write = [*args, "write", "--subject", "S", "--summary", "T", "--supersedes", "missing"]
    assert main(write) == 1
    assert "missing" in capsys.readouterr().err
    assert main([*args, "verify", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert JsonMemoBoxStore(args[1]).list_index() == []


def test_empty_project_filters(store, capsys):
    assert main(["--store", str(store.root), "curate", "duplicates", "--project", ""]) == 0
    output = capsys.readouterr().out
    assert ":title" in output and "other" not in output


def test_promote_and_expand_home_without_trace(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    source = JsonMemoBoxStore("~/project")
    source.add_mail(MemoryMail("x", "S", "T"))
    assert source.root == tmp_path / "project"
    assert (
        main(["--store", "~/project", "promote", "x", "--global-store", "~/global", "--with-raw"])
        == 0
    )
    promoted = capsys.readouterr().out.split()[-1]
    assert not JsonMemoBoxStore(tmp_path / "global").trace_path(promoted).exists()


def test_cli_trace_rejects_nonfinite(tmp_path):
    path = tmp_path / "input"
    path.write_bytes(b'{"score":NaN}')
    with pytest.raises(ValueError):
        read_raw_trace(str(path))


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_trace_distinguishes_nonfinite_json_from_prose(tmp_path, number):
    path = tmp_path / "input"
    line = f"{number} happened during calibration"
    path.write_text(f'{line}\n{{"score": 1.25}}\n"{number}"\n', encoding="utf-8")
    assert read_raw_trace(str(path)) == [line, {"score": 1.25}, {"value": number}]
    for event in (number, f'{{"score": {number}}}', f'{{"score": {number}, "score": 0}}'):
        path.write_text(event, encoding="utf-8")
        with pytest.raises(ValueError, match="Non-finite JSON number"):
            read_raw_trace(str(path))


@pytest.mark.parametrize(
    "command",
    [
        ["curate", "duplicates"],
        ["status", "x", "pinned"],
        ["promote", "x"],
        ["verify"],
        ["rebuild-index"],
    ],
)
def test_missing_store_maintenance_is_non_creating(tmp_path, command):
    root = tmp_path / "missing"
    assert main(["--store", str(root), *command]) == 1
    assert not root.exists()


def test_cli_file_inputs_and_maintenance_reports(tmp_path, capsys):
    path = tmp_path / "body"
    path.write_text("Details", encoding="utf-8")
    trace = tmp_path / "input"
    trace.write_bytes(b"\nplain text\n[1]\n")
    args = ["--store", str(tmp_path / "store")]
    assert (
        main(
            [
                *args,
                "write",
                "--subject",
                "记忆",
                "--summary",
                "T",
                "--body-file",
                str(path),
                "--artifact",
                "file:README",
                "--source-ref",
                "url:https://example.org",
                "--raw-trace-file",
                str(trace),
            ]
        )
        == 0
    )
    mail_id = capsys.readouterr().out.strip()
    store = JsonMemoBoxStore(args[1])
    assert store.open_raw_trace(mail_id) == [{"text": "plain text"}, {"value": [1]}]
    assert store.open_mail(mail_id).context == "Details"
    assert main([*args, "status", mail_id, "archived", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "archived"
    assert main([*args, "verify"]) == 0
    assert "verified" in capsys.readouterr().out
    assert main([*args, "rebuild-index"]) == 0
    assert "rebuilt" in capsys.readouterr().out
    store.mail_path(mail_id).write_bytes(b"{}")
    assert main([*args, "rebuild-index"]) == 1
    assert "invalid_mail" in capsys.readouterr().out
