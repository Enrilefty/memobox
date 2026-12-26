from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.summarize import load_task_ids, parse_runs, validate_run
from memobox._files import atomic_write, file_lock, reject_link


def append_run(results: Path, tasks: Path, run: dict[str, Any]) -> dict[str, Any]:
    """Validate one real run and append exactly one JSONL record."""

    normalized = validate_run(run)
    task_ids = load_task_ids(tasks)
    if normalized["task_id"] not in task_ids:
        raise ValueError(f"unknown task_id: {normalized['task_id']}")

    # Do not persist the compatibility-only v0.1 field in new records.
    normalized.pop("used_memory_ids", None)
    encoded = (
        json.dumps(normalized, allow_nan=False, ensure_ascii=False, sort_keys=True) + "\n"
    ).encode("utf-8")
    lock_path = results.with_name(results.name + ".lock")
    results.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(lock_path):
        reject_link(results)
        original = results.read_bytes() if results.exists() else b""
        text = original.decode("utf-8")
        existing = parse_runs(text) if text.strip() else []
        run_ids = {normalized["run_id"]}
        for item in existing:
            if item["run_id"] in run_ids:
                raise ValueError(f"duplicate run_id: {item['run_id']}")
            run_ids.add(item["run_id"])
            if item["context_unit"] != normalized["context_unit"]:
                raise ValueError("context_unit must match existing runs")
        if not existing:
            original = b""
        elif not original.endswith(b"\n"):
            original += b"\n"
        atomic_write(results, original + encoded)
    return normalized


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Append one completed MemoBox A/B/C dogfood run."
    )
    parser.add_argument("results", type=Path, help="JSONL results file to append")
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(__file__).with_name("tasks.json"),
        help="Task definitions; task_id must already exist here.",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--group", required=True, choices=("A", "B", "C"))
    parser.add_argument("--correctness", required=True, type=float)
    parser.add_argument("--evidence-seconds", required=True, type=float)
    parser.add_argument("--investigation-commands", required=True, type=int)
    parser.add_argument("--context-units", required=True, type=int)
    parser.add_argument("--context-unit", required=True)
    parser.add_argument("--stale-memory-misuses", required=True, type=int)
    parser.add_argument("--maintenance-seconds", required=True, type=float)
    parser.add_argument("--opened-memory-id", action="append", default=[])
    parser.add_argument("--reused-memory-id", action="append", default=[])
    parser.add_argument("--notes")
    parser.add_argument("--json", action="store_true", dest="json_output")
    args = parser.parse_args(argv)

    run: dict[str, Any] = {
        "run_id": args.run_id,
        "task_id": args.task_id,
        "group": args.group,
        "correctness": args.correctness,
        "evidence_seconds": args.evidence_seconds,
        "investigation_commands": args.investigation_commands,
        "context_units": args.context_units,
        "context_unit": args.context_unit,
        "stale_memory_misuses": args.stale_memory_misuses,
        "maintenance_seconds": args.maintenance_seconds,
        "opened_memory_ids": args.opened_memory_id,
        "reused_memory_ids": args.reused_memory_id,
    }
    if args.notes is not None:
        run["notes"] = args.notes
    try:
        recorded = append_run(args.results, args.tasks, run)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json_output:
        print(json.dumps(recorded, allow_nan=False, ensure_ascii=False, sort_keys=True))
    else:
        print(f"recorded {recorded['run_id']} -> {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
