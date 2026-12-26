from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from evals.record import append_run
from evals.summarize import load_runs, load_task_ids, summarize, validate_run

ROOT = Path(__file__).resolve().parents[1]


def test_example_dogfood_results_cover_paired_tasks_and_pass() -> None:
    report = summarize(
        load_runs(ROOT / "evals" / "example-results.jsonl"),
        load_task_ids(ROOT / "evals" / "tasks.json"),
    )

    assert report["passes"] is True
    assert report["groups"]["C"]["reuse_rate"] == 1.0


def test_example_results_follow_current_run_schema_required_fields() -> None:
    schema = json.loads((ROOT / "evals" / "run.schema.json").read_text(encoding="utf-8"))
    required = set(schema["required"])
    raw_runs = [
        json.loads(line)
        for line in (ROOT / "evals" / "example-results.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    assert raw_runs
    assert all(required <= run.keys() for run in raw_runs)


def test_dogfood_summary_rejects_unpaired_task_groups() -> None:
    shared = {
        "correctness": 1.0,
        "evidence_seconds": 10,
        "investigation_commands": 1,
        "context_units": 100,
        "context_unit": "tokens",
        "stale_memory_misuses": 0,
        "maintenance_seconds": 0,
        "used_memory_ids": [],
    }
    runs = [
        shared | {"run_id": "hard-A", "task_id": "hard", "group": "A"},
        shared | {"run_id": "hard-B", "task_id": "hard", "group": "B"},
        shared | {"run_id": "easy-C", "task_id": "easy", "group": "C"},
    ]

    with pytest.raises(ValueError, match="equal paired A/B/C runs"):
        summarize(runs, {"hard", "easy"})


def test_append_run_records_opened_and_reused_ids(tmp_path: Path) -> None:
    tasks = tmp_path / "tasks.json"
    tasks.write_text('[{"id":"real-task"}]', encoding="utf-8")
    results = tmp_path / "results.jsonl"
    run = {
        "run_id": "real-task-C-1",
        "task_id": "real-task",
        "group": "C",
        "correctness": 1.0,
        "evidence_seconds": 12.5,
        "investigation_commands": 2,
        "context_units": 300,
        "context_unit": "tokens",
        "stale_memory_misuses": 0,
        "maintenance_seconds": 1.5,
        "opened_memory_ids": ["opened", "reused"],
        "reused_memory_ids": ["reused"],
    }

    append_run(results, tasks, run)

    assert load_runs(results) == [run]


def test_append_run_rejects_unknown_task_without_writing(tmp_path: Path) -> None:
    tasks = tmp_path / "tasks.json"
    tasks.write_text('[{"id":"known"}]', encoding="utf-8")
    results = tmp_path / "results.jsonl"
    run = {
        "run_id": "invented-C-1",
        "task_id": "invented",
        "group": "C",
        "correctness": 1.0,
        "evidence_seconds": 1,
        "investigation_commands": 1,
        "context_units": 1,
        "context_unit": "tokens",
        "stale_memory_misuses": 0,
        "maintenance_seconds": 0,
        "opened_memory_ids": [],
        "reused_memory_ids": [],
    }

    with pytest.raises(ValueError, match="unknown task_id"):
        append_run(results, tasks, run)

    assert not results.exists()


def test_concurrent_recorders_append_duplicate_run_only_once(tmp_path: Path) -> None:
    tasks = tmp_path / "tasks.json"
    tasks.write_text('[{"id":"real-task"}]', encoding="utf-8")
    results = tmp_path / "results.jsonl"
    command = [
        sys.executable,
        str(ROOT / "evals" / "record.py"),
        str(results),
        "--tasks",
        str(tasks),
        "--run-id",
        "same-run",
        "--task-id",
        "real-task",
        "--group",
        "C",
        "--correctness",
        "1",
        "--evidence-seconds",
        "1",
        "--investigation-commands",
        "1",
        "--context-units",
        "1",
        "--context-unit",
        "tokens",
        "--stale-memory-misuses",
        "0",
        "--maintenance-seconds",
        "0",
    ]

    processes = [
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(2)
    ]
    completed = [process.communicate() + (process.returncode,) for process in processes]

    assert sorted(item[2] for item in completed) == [0, 2]
    assert len(load_runs(results)) == 1


def test_validate_run_rejects_reuse_that_was_not_opened() -> None:
    run = {
        "run_id": "task-C-1",
        "task_id": "task",
        "group": "C",
        "correctness": 1.0,
        "evidence_seconds": 1,
        "investigation_commands": 1,
        "context_units": 1,
        "context_unit": "tokens",
        "stale_memory_misuses": 0,
        "maintenance_seconds": 0,
        "opened_memory_ids": [],
        "reused_memory_ids": ["not-opened"],
    }

    with pytest.raises(ValueError, match="subset"):
        validate_run(run)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("investigation_commands", 1.5, "non-negative integer"),
        ("correctness", float("nan"), "finite"),
        ("unexpected", 1, "unknown unexpected"),
    ],
)
def test_validate_run_rejects_malformed_key_fields(
    field: str, value: object, message: str
) -> None:
    run = {
        "run_id": "task-A-1",
        "task_id": "task",
        "group": "A",
        "correctness": 1.0,
        "evidence_seconds": 1,
        "investigation_commands": 1,
        "context_units": 1,
        "context_unit": "tokens",
        "stale_memory_misuses": 0,
        "maintenance_seconds": 0,
        "opened_memory_ids": [],
        "reused_memory_ids": [],
    }
    run[field] = value

    with pytest.raises(ValueError, match=message):
        validate_run(run)


def test_validate_run_rejects_memobox_usage_in_baselines() -> None:
    run = {
        "run_id": "task-B-1",
        "task_id": "task",
        "group": "B",
        "correctness": 1.0,
        "evidence_seconds": 1,
        "investigation_commands": 1,
        "context_units": 1,
        "context_unit": "tokens",
        "stale_memory_misuses": 0,
        "maintenance_seconds": 0,
        "opened_memory_ids": ["memobox-id"],
        "reused_memory_ids": [],
    }

    with pytest.raises(ValueError, match="group B cannot use MemoBox ids"):
        validate_run(run)


def run_for(group="C", **changes):
    return {
        "run_id": group,
        "task_id": "t",
        "group": group,
        "correctness": 1,
        "evidence_seconds": 100,
        "investigation_commands": 10,
        "context_units": 10,
        "context_unit": "tokens",
        "stale_memory_misuses": 0,
        "maintenance_seconds": 0,
        "opened_memory_ids": [],
        "reused_memory_ids": [],
    } | changes


@pytest.fixture
def tasks(tmp_path):
    path = tmp_path / "tasks.json"
    path.write_bytes(b'[{"id":"t"}]')
    return path


def test_negative_savings_and_zero_baseline(tasks, tmp_path, capsys):
    from evals.summarize import main

    runs = [
        run_for("A", investigation_commands=0),
        run_for("B"),
        run_for(evidence_seconds=200, maintenance_seconds=5),
    ]
    results = tmp_path / "runs"
    results.write_text("\n".join(map(json.dumps, runs)), encoding="utf-8")
    args = [str(results), "--tasks", str(tasks)]
    assert main([*args, "--json"]) == 1
    report = json.loads(capsys.readouterr().out, parse_constant=pytest.fail)
    assert report["comparison"]["evidence_time_reduction_pct"] == -100
    assert report["comparison"]["investigation_command_reduction_pct"] is None
    assert report["comparison"]["maintenance_pct_of_saved_time"] is None
    assert main(args) == 1
    assert "n/a" in capsys.readouterr().out


def test_append_empty_and_unterminated_results(tasks, tmp_path):
    results = tmp_path / "runs"
    results.write_bytes(b" \n\t")
    append_run(results, tasks, run_for("A"))
    results.write_bytes(results.read_bytes().rstrip())
    append_run(results, tasks, run_for("B"))
    assert load_runs(results) == [run_for("A"), run_for("B")]


@pytest.mark.parametrize("name", ["runs", "runs.lock"])
def test_refuse_linked_results_and_lock(tasks, tmp_path, name):
    target = tmp_path / "target"
    target.touch()
    try:
        (tmp_path / name).symlink_to(target)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises((OSError, ValueError), match="symlink"):
        append_run(tmp_path / "runs", tasks, run_for())
    assert not target.read_bytes()


def test_failed_replace_preserves_results(tasks, tmp_path, monkeypatch):
    results = tmp_path / "runs"
    append_run(results, tasks, run_for("A"))
    before = results.read_bytes()

    def fail(*args):
        raise OSError("replace failed")

    monkeypatch.setattr("os.replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        append_run(results, tasks, run_for("B"))
    assert results.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_error_line_numbers(tmp_path):
    file = tmp_path / "runs"
    file.write_bytes(b"\n\n{broken")
    with pytest.raises(ValueError, match="line 3, column 2"):
        load_runs(file)


@pytest.mark.parametrize("field", ["run_id", "task_id", "context_unit"])
def test_no_padded_identifiers(field):
    with pytest.raises(ValueError):
        validate_run(run_for(**{field: "padded "}))


@pytest.mark.parametrize("values", [[], {}, [None], [{"id": " x"}], [{"id": "t"}] * 2])
def test_malformed_tasks(tasks, values):
    tasks.write_text(json.dumps(values), encoding="utf-8")
    with pytest.raises(ValueError):
        load_task_ids(tasks)


def test_record_cli_and_rejections(tasks, tmp_path, capsys):
    from evals.record import main

    results = tmp_path / "subdir" / "runs"
    args = [
        str(results),
        "--tasks",
        str(tasks),
        "--task-id",
        "t",
        "--group",
        "C",
        "--correctness",
        "1",
        "--evidence-seconds",
        "1",
        "--investigation-commands",
        "2",
        "--context-units",
        "3",
        "--stale-memory-misuses",
        "0",
        "--maintenance-seconds",
        "0",
        "--opened-memory-id",
        "one",
        "--reused-memory-id",
        "one",
        "--notes",
        "test",
    ]
    first = [*args, "--run-id", "first", "--context-unit", "tokens"]
    assert main([*first, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == load_runs(results)[0]
    assert main(first) == 2
    assert "duplicate run_id" in capsys.readouterr().err
    assert main([*args, "--run-id", "second", "--context-unit", "chars"]) == 2
    assert "context_unit" in capsys.readouterr().err
    assert main([*args, "--run-id", "second", "--context-unit", "tokens"]) == 0
    assert "recorded second" in capsys.readouterr().out
    assert len(load_runs(results)) == 2


def test_summary_cli_pass_and_error(tmp_path, capsys):
    from evals.summarize import main

    assert main([str(ROOT / "evals" / "example-results.jsonl")]) == 0
    assert "OVERALL PASS" in capsys.readouterr().out
    empty = tmp_path / "empty"
    empty.touch()
    assert main([str(empty)]) == 2
    assert "no runs" in capsys.readouterr().err


@pytest.mark.parametrize(
    "changes",
    [
        {"run_id": ""},
        {"group": "D"},
        {"correctness": False},
        {"correctness": 1.1},
        {"notes": 1},
        {"opened_memory_ids": "id"},
        {"opened_memory_ids": ["a", "a"]},
        {"used_memory_ids": ["wrong"]},
        {"group": "A", "maintenance_seconds": 1},
        {"group": "B", "stale_memory_misuses": 1},
        {"evidence_seconds": 10**400},
    ],
)
def test_invalid_run_values(changes):
    with pytest.raises(ValueError):
        validate_run(run_for(**changes))


@pytest.mark.parametrize(
    "missing", [["correctness"], ["opened_memory_ids"], ["opened_memory_ids", "reused_memory_ids"]]
)
def test_missing_fields(missing):
    run = run_for()
    for key in missing:
        del run[key]
    with pytest.raises(ValueError, match="missing"):
        validate_run(run)


def test_legacy_compatibility(tasks, tmp_path):
    legacy = run_for(used_memory_ids=["a"])
    del legacy["opened_memory_ids"], legacy["reused_memory_ids"]
    path = tmp_path / "runs"
    append_run(path, tasks, legacy)
    assert load_runs(path) == [run_for(opened_memory_ids=["a"], reused_memory_ids=["a"])]


@pytest.mark.parametrize(
    ("runs", "expected", "error"),
    [
        ([run_for(), run_for()], {"t"}, "duplicate run_id"),
        ([run_for()], {"y"}, "unknown task"),
        ([run_for()], {"t", "y"}, "missing task"),
        ([run_for(), run_for("A", context_unit="chars")], {"t"}, "context_unit"),
        ([], set(), "task"),
        ([[]], {"t"}, "object"),
    ],
)
def test_inconsistent_datasets(runs, expected, error):
    with pytest.raises(ValueError, match=error):
        summarize(runs, expected)


def test_zero_time_baseline_and_negative_commands():
    report = summarize(
        [run_for("A", evidence_seconds=0), run_for("B"), run_for(investigation_commands=12)], {"t"}
    )
    assert report["comparison"]["evidence_time_reduction_pct"] is None
    assert report["comparison"]["investigation_command_reduction_pct"] == -20
    assert not report["passes"]


@pytest.mark.parametrize("value", ["NaN", "-Infinity", "1e999"])
def test_nonfinite_json_on_disk(tmp_path, value):
    path = tmp_path / "runs"
    path.write_text('{"score":' + value + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        load_runs(path)


@pytest.mark.parametrize(
    "command",
    [
        ["-m", "evals.summarize", "evals/example-results.jsonl", "--json"],
        ["evals/record.py", "--help"],
    ],
)
def test_standalone_scripts_without_installation(command):
    result = subprocess.run(
        [sys.executable, "-E", "-S", *command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    if "--json" in command:
        assert json.loads(result.stdout)["passes"] is True
    else:
        assert "--run-id" in result.stdout
