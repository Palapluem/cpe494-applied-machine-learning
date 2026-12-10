#!/usr/bin/env python3
"""Combine completed WASD sessions while preserving their provenance."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

from naive_bayes import (
    CSV_COLUMNS,
    Example,
    TrainingDataError,
    read_examples,
    recording_hash,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_COLUMNS = CSV_COLUMNS + (
    "session_id",
    "session_hash",
    "action_index",
    "collection_mode",
    "source_file",
    "row_hash",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        action="append",
        default=None,
        help="session folder to combine; may be supplied more than once",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        action="append",
        default=None,
        help="history CSV to include directly; may be supplied more than once",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "history_all.csv")
    return parser.parse_args()


def coverage_summary(examples: list[Example]) -> dict[str, object]:
    """Summarize action balance and observed sensor-state coverage."""
    action_counts = Counter(example.action for example in examples)
    states_by_action: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for example in examples:
        states_by_action[example.action].add(example.features)
    return {
        "action_counts": {action: action_counts[action] for action in ("F", "B", "L", "R")},
        "unique_sensor_states": len({example.features for example in examples}),
        "unique_state_action_pairs": len(
            {(example.features, example.action) for example in examples}
        ),
        "unique_states_by_action": {
            action: len(states_by_action[action]) for action in ("F", "B", "L", "R")
        },
    }


def collection_mode_for(source: Path, row: dict[str, str]) -> str:
    """Keep declared provenance, or identify the known A4 and A7 input paths."""
    declared_mode = (row.get("collection_mode") or "").strip()
    if declared_mode:
        return declared_mode
    resolved_source = source.expanduser().resolve()
    if resolved_source == (ROOT / "data" / "history_from_a4.csv").resolve():
        return "previous_assignment"
    manual_session_dir = (ROOT / "data" / "sessions").resolve()
    if resolved_source.parent == manual_session_dir:
        return "manual"
    return "unspecified"


def combine(
    input_dir: Path | Sequence[Path],
    output: Path,
    input_files: Sequence[Path] = (),
) -> int:
    output = output.expanduser().resolve()
    input_dirs = [input_dir] if isinstance(input_dir, Path) else list(input_dir)
    sources = {
        path.resolve()
        for folder in input_dirs
        for path in folder.expanduser().resolve().glob("history_*.csv")
    }
    sources.update(path.expanduser().resolve() for path in input_files)
    sources = sorted(sources)
    sources = [path for path in sources if path.resolve() != output]
    if not sources:
        folders = ", ".join(str(folder) for folder in input_dirs)
        files = ", ".join(str(path) for path in input_files)
        source_label = ", ".join(value for value in (folders, files) if value) or "the supplied sources"
        raise TrainingDataError(f"No history CSV files found in {source_label}")

    hashes: dict[str, Path] = {}
    session_ids: dict[str, Path] = {}
    source_hashes: dict[Path, str] = {}
    source_examples: dict[Path, list[Example]] = {}
    for source in sources:
        examples = read_examples(source)
        session_id = examples[0].session_id or source.stem
        previous_session = session_ids.get(session_id)
        if previous_session is not None:
            raise TrainingDataError(
                f"{source.name} reuses session ID {session_id!r} from {previous_session.name}"
            )
        session_ids[session_id] = source
        digest = recording_hash(examples)
        previous = hashes.get(digest)
        if previous is not None:
            raise TrainingDataError(
                f"{source.name} duplicates the recording in {previous.name}; "
                "remove the extra copy before combining sessions"
            )
        hashes[digest] = source
        source_hashes[source] = digest
        source_examples[source] = examples

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    row_count = 0
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            newline="",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_name = stream.name
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            for source in sources:
                digest = source_hashes[source]
                with source.open("r", newline="", encoding="utf-8-sig") as input_stream:
                    reader = csv.DictReader(input_stream)
                    examples = source_examples[source]
                    for action_index, (row, example) in enumerate(zip(reader, examples, strict=True)):
                        existing_id = (row.get("session_id") or "").strip()
                        session_id = existing_id or source.stem
                        writer.writerow(
                            {
                                **{column: row[column] for column in CSV_COLUMNS},
                                "session_id": session_id,
                                "session_hash": digest,
                                "action_index": row.get("action_index") or str(action_index),
                                "collection_mode": collection_mode_for(source, row),
                                "source_file": source.name,
                                "row_hash": example.row_hash,
                            }
                        )
                        row_count += 1
        os.replace(temporary_name, output)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return row_count


if __name__ == "__main__":
    args = parse_args()
    input_dirs = args.input_dir or ([] if args.input_file else [ROOT / "data" / "sessions"])
    try:
        row_count = combine(input_dirs, args.output, args.input_file or ())
    except (OSError, KeyError, TypeError, ValueError, TrainingDataError) as exc:
        raise SystemExit(f"Could not combine demonstration sessions: {exc}") from exc
    print(f"Combined {row_count} actions into {args.output.expanduser().resolve()}")
    summary = coverage_summary(read_examples(args.output.expanduser().resolve()))
    print(f"Action counts (F/B/L/R): {summary['action_counts']}")
    print(
        "Sensor coverage: "
        f"{summary['unique_sensor_states']} states, "
        f"{summary['unique_state_action_pairs']} state-action pairs; "
        f"states by action={summary['unique_states_by_action']}"
    )
