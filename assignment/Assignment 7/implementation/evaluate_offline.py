#!/usr/bin/env python3
"""Evaluate action prediction on demonstrations from separate sessions."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from naive_bayes import (
    ACTIONS,
    CategoricalNaiveBayes,
    Example,
    TrainingDataError,
    read_examples,
)


DUPLICATE_SEQUENCE_ROWS = 8
LOW_VARIETY_SEQUENCE_ROWS = 30


def _sequence_fingerprints(rows: list[Example]) -> set[tuple[str, ...]]:
    """Find exact multi-row sequences that may link recordings across sessions."""
    fingerprints: set[tuple[str, ...]] = set()
    session_id = None
    run: list[str] = []

    def add_run() -> None:
        for size, distinct in ((DUPLICATE_SEQUENCE_ROWS, 4), (LOW_VARIETY_SEQUENCE_ROWS, 2)):
            for start in range(len(run) - size + 1):
                window = tuple(run[start : start + size])
                if len(set(window)) >= distinct:
                    fingerprints.add(window)

    for row in rows:
        if row.session_id != session_id:
            add_run()
            session_id = row.session_id
            run = []
        if row.row_hash is not None:
            run.append(row.row_hash)
        else:
            add_run()
            run = []
    add_run()
    return fingerprints


def _score_predictions(actual: list[str], predicted: list[str]) -> dict:
    confusion = {action: {guess: 0 for guess in ACTIONS} for action in ACTIONS}
    for truth, guess in zip(actual, predicted, strict=True):
        confusion[truth][guess] += 1

    per_action = {}
    recalls = []
    f1_values = []
    correct = 0
    for action in ACTIONS:
        support = sum(confusion[action].values())
        true_positive = confusion[action][action]
        false_positive = sum(confusion[other][action] for other in ACTIONS if other != action)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_action[action] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if support:
            recalls.append(recall)
        f1_values.append(f1)
        correct += true_positive

    total = len(actual)
    return {
        "accuracy": correct / total,
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else 0.0,
        "supported_actions": [action for action in ACTIONS if per_action[action]["support"]],
        "macro_f1": sum(f1_values) / len(ACTIONS),
        "per_action": per_action,
        "confusion_matrix": confusion,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="combined training-session CSV")
    parser.add_argument("--test", type=Path, help="held-out-session CSV")
    parser.add_argument(
        "--group-cv",
        type=Path,
        help="run leave-one-session-out evaluation on this combined history CSV",
    )
    parser.add_argument(
        "--m-estimate-weight", "--prior-weight", dest="m_estimate_weight",
        type=float, default=1.0,
        help="lecture m-estimate weight (m >= 1; --prior-weight is an alias)",
    )
    args = parser.parse_args()
    if args.group_cv is not None:
        if args.train is not None or args.test is not None:
            parser.error("--group-cv cannot be combined with --train or --test")
    elif args.train is None or args.test is None:
        parser.error("provide both --train and --test, or use --group-cv")
    if not math.isfinite(args.m_estimate_weight) or args.m_estimate_weight < 1:
        parser.error("--m-estimate-weight must be a finite number of at least 1")
    return args


def evaluate(
    train_path: Path,
    test_path: Path,
    m_estimate_weight: float = 1.0,
) -> dict:
    train = read_examples(train_path)
    test = read_examples(test_path)

    train_groups = {row.session_id for row in train}
    test_groups = {row.session_id for row in test}
    if None in train_groups or None in test_groups:
        raise TrainingDataError(
            "Offline evaluation requires session_id on every row. "
            "Combine recorded sessions with combine_histories.py first."
        )
    if any(row.session_hash is None for row in train + test):
        raise TrainingDataError(
            "Offline evaluation requires session_hash on every row. "
            "Rebuild the combined files with combine_histories.py first."
        )
    for split_name, rows in (("training", train), ("holdout", test)):
        hashes_by_session: dict[str, set[str]] = {}
        for row in rows:
            hashes_by_session.setdefault(row.session_id, set()).add(row.session_hash)
        inconsistent = [session for session, hashes in hashes_by_session.items() if len(hashes) != 1]
        if inconsistent:
            raise TrainingDataError(
                f"{split_name.capitalize()} data has inconsistent session_hash values "
                f"for session IDs: {sorted(inconsistent)}"
            )
    overlap = train_groups & test_groups
    if overlap:
        raise TrainingDataError(f"Training and holdout share sessions: {sorted(overlap)}")
    train_hashes = {row.session_hash for row in train if row.session_hash is not None}
    test_hashes = {row.session_hash for row in test if row.session_hash is not None}
    repeated_recordings = train_hashes & test_hashes
    if repeated_recordings:
        raise TrainingDataError(
            "Training and holdout contain duplicate recordings with different session IDs"
        )
    repeated_sequences = _sequence_fingerprints(train) & _sequence_fingerprints(test)
    if repeated_sequences:
        sequence_size = min(map(len, repeated_sequences))
        raise TrainingDataError(
            "Training and holdout share an exact sequence of "
            f"{sequence_size} sensor/action rows; inspect the recordings' provenance"
        )

    test_support = Counter(row.action for row in test)
    if not all(test_support[action] for action in ACTIONS):
        raise TrainingDataError(
            "Held-out sessions must include examples of all four actions for the planned macro metrics"
        )

    model = CategoricalNaiveBayes(m_estimate_weight=m_estimate_weight).fit(train)
    actual = [row.action for row in test]
    model_predictions = [model.predict(row.features) for row in test]
    model_metrics = _score_predictions(actual, model_predictions)

    majority_action = max(ACTIONS, key=lambda action: model.class_counts[action])
    majority_predictions = [majority_action] * len(test)
    majority_metrics = _score_predictions(actual, majority_predictions)

    total = len(test)
    return {
        "train_rows": len(train),
        "test_rows": total,
        "train_sessions": len(train_groups),
        "test_sessions": len(test_groups),
        "m_estimate_weight": m_estimate_weight,
        **model_metrics,
        "majority_baseline": {
            "action": majority_action,
            **majority_metrics,
        },
    }


def evaluate_grouped(data_path: Path, m_estimate_weight: float = 1.0) -> dict:
    """Evaluate each complete session once while training on every other session."""
    if not math.isfinite(m_estimate_weight) or m_estimate_weight < 1:
        raise ValueError("m-estimate weight must be a finite number of at least 1")
    rows = read_examples(data_path)
    groups: dict[str, list[Example]] = {}
    hashes_by_session: dict[str, set[str]] = {}
    for row in rows:
        if row.session_id is None or row.session_hash is None:
            raise TrainingDataError(
                "Grouped evaluation requires session_id and session_hash on every row"
            )
        groups.setdefault(row.session_id, []).append(row)
        hashes_by_session.setdefault(row.session_id, set()).add(row.session_hash)

    inconsistent = [session for session, hashes in hashes_by_session.items() if len(hashes) != 1]
    if inconsistent:
        raise TrainingDataError(
            f"Grouped data has inconsistent session_hash values for {sorted(inconsistent)}"
        )
    sessions_by_hash: dict[str, str] = {}
    for session, hashes in hashes_by_session.items():
        session_hash = next(iter(hashes))
        previous = sessions_by_hash.get(session_hash)
        if previous is not None and previous != session:
            raise TrainingDataError(
                f"Sessions {previous!r} and {session!r} contain the same recording"
            )
        sessions_by_hash[session_hash] = session

    seen_sequences: dict[tuple[str, ...], str] = {}
    for session, session_rows in groups.items():
        for sequence in _sequence_fingerprints(session_rows):
            previous = seen_sequences.get(sequence)
            if previous is not None and previous != session:
                raise TrainingDataError(
                    "Grouped data shares an exact sequence of "
                    f"{len(sequence)} sensor/action rows between {previous!r} and {session!r}; "
                    "inspect the recordings' provenance"
                )
            seen_sequences[sequence] = session

    all_actual: list[str] = []
    all_predicted: list[str] = []
    all_majority: list[str] = []
    fold_reports = []
    fold_f1 = []
    for held_out in sorted(groups):
        test = groups[held_out]
        train = [row for session, session_rows in groups.items() if session != held_out for row in session_rows]
        missing = [action for action in ACTIONS if not any(row.action == action for row in train)]
        if missing:
            raise TrainingDataError(
                f"Training folds without {held_out!r} lack action classes {missing}"
            )

        model = CategoricalNaiveBayes(m_estimate_weight=m_estimate_weight).fit(train)
        actual = [row.action for row in test]
        predicted = [model.predict(row.features) for row in test]
        majority_action = max(ACTIONS, key=lambda action: model.class_counts[action])
        majority = [majority_action] * len(test)
        model_metrics = _score_predictions(actual, predicted)
        fold_f1.append(model_metrics["macro_f1"])
        fold_reports.append(
            {
                "session_id": held_out,
                "train_rows": len(train),
                "test_rows": len(test),
                "test_action_support": dict(Counter(actual)),
                "metrics": model_metrics,
                "majority_baseline": {
                    "action": majority_action,
                    **_score_predictions(actual, majority),
                },
            }
        )
        all_actual.extend(actual)
        all_predicted.extend(predicted)
        all_majority.extend(majority)

    mean_f1 = sum(fold_f1) / len(fold_f1)
    fold_sd = math.sqrt(sum((score - mean_f1) ** 2 for score in fold_f1) / len(fold_f1))
    return {
        "evaluation": "leave_one_session_out",
        "m_estimate_weight": m_estimate_weight,
        "sessions": len(groups),
        "rows": len(rows),
        "mean_fold_macro_f1": mean_f1,
        "population_sd_fold_macro_f1": fold_sd,
        "pooled": _score_predictions(all_actual, all_predicted),
        "pooled_majority_baseline": _score_predictions(all_actual, all_majority),
        "folds": fold_reports,
    }


if __name__ == "__main__":
    args = parse_args()
    try:
        report = (
            evaluate_grouped(args.group_cv, args.m_estimate_weight)
            if args.group_cv is not None
            else evaluate(args.train, args.test, args.m_estimate_weight)
        )
    except (OSError, TrainingDataError, ValueError) as exc:
        raise SystemExit(f"Offline evaluation stopped: {exc}") from exc
    print(json.dumps(report, indent=2, sort_keys=True))
