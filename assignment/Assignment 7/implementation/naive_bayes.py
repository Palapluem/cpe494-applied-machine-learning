"""Categorical Naive Bayes for the nine discrete PyNBSimbot sensors."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


SENSOR_COLUMNS = tuple(f"ir{index}" for index in range(8)) + ("angle",)
ACTION_COLUMNS = ("turn", "move")
CSV_COLUMNS = SENSOR_COLUMNS + ACTION_COLUMNS

IR_BINS = ("C", "N", "M", "F", "L")
SMELL_BINS = ("C", "L", "R", "A", "Z", "B")
# The worksheet's center sector is 20 degrees wide in total.
SMELL_CENTER_HALF_WIDTH = 10
ACTIONS = ("F", "B", "L", "R")
ACTION_COMMANDS = {
    "F": (0, 5),
    "B": (0, -5),
    "L": (-5, 0),
    "R": (5, 0),
}
ACTION_LABELS = {command: action for action, command in ACTION_COMMANDS.items()}


class TrainingDataError(ValueError):
    """Raised when a history file cannot support the requested model."""


class NoPredictionError(ValueError):
    """Raised when every action has zero likelihood for an observation."""


@dataclass(frozen=True)
class Example:
    features: tuple[str, ...]
    action: str
    session_id: str | None = None
    session_hash: str | None = None
    row_hash: str | None = None


def distance_bin(distance: float) -> str:
    if not math.isfinite(distance) or not 0 <= distance <= 100:
        raise ValueError(f"IR distance must be between 0 and 100, got {distance!r}")
    if distance < 10:
        return "C"
    if distance < 25:
        return "N"
    if distance < 50:
        return "M"
    if distance < 75:
        return "F"
    return "L"


def smell_bin(angle: float) -> str:
    if not math.isfinite(angle) or not -180 <= angle <= 180:
        raise ValueError(f"Smell angle must be between -180 and 180, got {angle!r}")
    if -SMELL_CENTER_HALF_WIDTH <= angle <= SMELL_CENTER_HALF_WIDTH:
        return "C"
    if SMELL_CENTER_HALF_WIDTH < angle < 45:
        return "R"
    if 45 <= angle < 90:
        return "Z"
    if -45 < angle < -SMELL_CENTER_HALF_WIDTH:
        return "L"
    if -90 < angle <= -45:
        return "A"
    return "B"


def encode_sensors(values: Sequence[float]) -> tuple[str, ...]:
    if len(values) != len(SENSOR_COLUMNS):
        raise ValueError(f"Expected 9 sensor values, got {len(values)}")
    distances = tuple(distance_bin(float(value)) for value in values[:8])
    return distances + (smell_bin(float(values[8])),)


def action_from_command(turn: float, move: float) -> str:
    pair = (float(turn), float(move))
    if not all(math.isfinite(value) for value in pair):
        raise ValueError(f"Action values must be finite, got {pair!r}")
    if any(not value.is_integer() for value in pair):
        raise ValueError(f"Action values must be whole numbers, got {pair!r}")
    command = (int(pair[0]), int(pair[1]))
    try:
        return ACTION_LABELS[command]
    except KeyError as exc:
        raise ValueError(f"Unsupported action pair {command!r}. Record WASD actions only.") from exc


def observation_action_hash(sensor_values: Sequence[float], action: str) -> str:
    """Fingerprint one raw sensor/action row without depending on CSV formatting."""
    payload = [
        [format(float(value), ".17g") for value in sensor_values],
        ACTION_COMMANDS[action],
    ]
    canonical = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def recording_hash(examples: Iterable[Example]) -> str:
    """Fingerprint an ordered session from its validated row fingerprints."""
    digest = hashlib.sha256()
    for example in examples:
        if example.row_hash is None:
            raise TrainingDataError("Cannot hash a recording without row fingerprints")
        digest.update(example.row_hash.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def read_examples(path: str | Path) -> list[Example]:
    """Read sensor/action rows by name and validate them before fitting."""
    source = Path(path)
    examples: list[Example] = []

    try:
        stream = source.open("r", newline="", encoding="utf-8-sig")
    except OSError as exc:
        raise TrainingDataError(f"Could not open history file {source}: {exc}") from exc

    with stream:
        reader = csv.DictReader(stream)
        if len(reader.fieldnames or ()) != len(set(reader.fieldnames or ())):
            raise TrainingDataError(f"{source} contains duplicate column names")
        fieldnames = set(reader.fieldnames or ())
        missing = [column for column in CSV_COLUMNS if column not in fieldnames]
        if missing:
            raise TrainingDataError(
                f"{source} is missing columns {missing}. Expected sensors, angle, turn, and move."
            )
        has_row_hash = "row_hash" in fieldnames
        has_session_hash = "session_hash" in fieldnames
        if has_session_hash and not {"session_id", "row_hash"} <= fieldnames:
            raise TrainingDataError(
                f"{source} has session_hash metadata without session_id and row_hash columns"
            )

        for line_number, row in enumerate(reader, start=2):
            try:
                values = [float(row[column]) for column in SENSOR_COLUMNS]
                features = encode_sensors(values)
                turn = float(row["turn"])
                move = float(row["move"])
                action = action_from_command(turn, move)
                computed_row_hash = observation_action_hash(values, action)
            except (TypeError, ValueError) as exc:
                raise TrainingDataError(f"{source}:{line_number}: {exc}") from exc

            if has_row_hash:
                stored_row_hash = (row.get("row_hash") or "").strip()
                if not stored_row_hash:
                    raise TrainingDataError(f"{source}:{line_number}: row_hash is empty")
                if stored_row_hash != computed_row_hash:
                    raise TrainingDataError(
                        f"{source}:{line_number}: row_hash does not match the sensor/action data"
                    )

            session_id = row.get("session_id")
            if session_id is not None:
                session_id = session_id.strip()
                if not session_id:
                    raise TrainingDataError(f"{source}:{line_number}: session_id is empty")
            session_hash = row.get("session_hash")
            if session_hash is not None:
                session_hash = session_hash.strip()
                if not session_hash:
                    raise TrainingDataError(f"{source}:{line_number}: session_hash is empty")
            if session_hash is not None and session_id is None:
                raise TrainingDataError(
                    f"{source}:{line_number}: session_hash requires a session_id"
                )
            examples.append(
                Example(features, action, session_id, session_hash, computed_row_hash)
            )

    if not examples:
        raise TrainingDataError(f"{source} has no training rows")
    if has_session_hash:
        sessions: dict[str, list[Example]] = {}
        for line_number, example in enumerate(examples, start=2):
            if example.session_id is None or example.session_hash is None:
                raise TrainingDataError(
                    f"{source}:{line_number}: session metadata must be present on every row"
                )
            sessions.setdefault(example.session_id, []).append(example)
        for session_id, rows in sessions.items():
            hashes = {row.session_hash for row in rows}
            if len(hashes) != 1:
                raise TrainingDataError(
                    f"{source}: inconsistent session_hash values for session {session_id!r}"
                )
            stored_hash = next(iter(hashes))
            if stored_hash != recording_hash(rows):
                raise TrainingDataError(
                    f"{source}: session_hash does not match the rows for session {session_id!r}"
                )
    return examples


class CategoricalNaiveBayes:
    """Categorical MAP classifier using the lecture's m-estimate smoothing."""

    def __init__(self, m_estimate_weight: float = 1.0) -> None:
        if not math.isfinite(m_estimate_weight) or m_estimate_weight < 1:
            raise ValueError("m-estimate weight must be a finite number of at least 1")
        self.m_estimate_weight = float(m_estimate_weight)
        self.class_counts: dict[str, int] = {}
        self.priors: dict[str, float] = {}
        self.tables: list[dict[str, dict[str, float]]] = []
        self.row_count = 0

    def fit(self, examples: Iterable[Example]) -> "CategoricalNaiveBayes":
        rows = list(examples)
        if not rows:
            raise TrainingDataError("Training data has no rows")

        class_counts = {action: 0 for action in ACTIONS}
        counts = [
            {value: {action: 0 for action in ACTIONS} for value in bins}
            for bins in (IR_BINS,) * 8 + (SMELL_BINS,)
        ]

        for row_number, row in enumerate(rows, start=1):
            if row.action not in class_counts:
                raise TrainingDataError(f"Training row {row_number} has unknown action {row.action!r}")
            if len(row.features) != len(SENSOR_COLUMNS):
                raise TrainingDataError(f"Training row {row_number} must contain 9 encoded features")
            class_counts[row.action] += 1
            for index, value in enumerate(row.features):
                if value not in counts[index]:
                    raise TrainingDataError(
                        f"Training row {row_number}, feature {index} has unknown bin {value!r}"
                    )
                counts[index][value][row.action] += 1

        absent = [action for action, count in class_counts.items() if count == 0]
        if absent:
            raise TrainingDataError(
                "Training data must contain all four actions. Missing "
                f"{absent}. Add WASD examples for every missing action before fitting the model."
            )

        row_count = len(rows)
        priors = {action: count / row_count for action, count in class_counts.items()}
        tables = []
        for feature_counts in counts:
            bins = {}
            for value, feature_class_counts in feature_counts.items():
                bins[value] = {
                    action: self._likelihood(
                        feature_class_counts[action], class_counts[action], len(feature_counts)
                    )
                    for action in ACTIONS
                }
            tables.append(bins)
        self.class_counts = class_counts
        self.row_count = row_count
        self.priors = priors
        self.tables = tables
        return self

    def _likelihood(self, count: int, class_count: int, categories: int) -> float:
        # Lecture m-estimate: (n_c + m p) / (n + m), using p = 1/K.
        # Divide through by m so large finite weights do not overflow.
        weight = self.m_estimate_weight
        return (count / weight + 1 / categories) / (class_count / weight + 1)

    def log_scores(self, features: Sequence[str]) -> dict[str, float]:
        self._require_fitted()
        if len(features) != len(SENSOR_COLUMNS):
            raise ValueError(f"Expected 9 encoded features, got {len(features)}")
        for index, value in enumerate(features):
            allowed = IR_BINS if index < 8 else SMELL_BINS
            if value not in allowed:
                raise ValueError(f"Feature {index} has unknown category {value!r}")

        scores = {}
        for action in ACTIONS:
            prior = self.priors[action]
            score = math.log(prior) if prior > 0 else -math.inf
            for index, value in enumerate(features):
                probability = self.tables[index].get(value, {}).get(action, 0.0)
                if probability == 0:
                    score = -math.inf
                    break
                score += math.log(probability)
            scores[action] = score
        return scores

    def predict(self, features: Sequence[str]) -> str:
        return self._best_action(self.log_scores(features))

    @staticmethod
    def _best_action(scores: dict[str, float]) -> str:
        action = max(ACTIONS, key=scores.__getitem__)
        if scores[action] == -math.inf:
            raise NoPredictionError(
                "No action has a finite MAP score; verify the fitted priors and CPTs."
            )
        return action

    def rank_actions(self, features: Sequence[str]) -> tuple[str, ...]:
        """Order actions by MAP score, using the assignment order for ties."""
        scores = self.log_scores(features)
        return tuple(sorted(ACTIONS, key=lambda action: (-scores[action], ACTIONS.index(action))))

    def predict_proba(self, features: Sequence[str]) -> dict[str, float]:
        return self._normalize(self.log_scores(features))

    def predict_with_proba(self, features: Sequence[str]) -> tuple[str, dict[str, float]]:
        """Return the MAP action and its full posterior from the same scores."""
        scores = self.log_scores(features)
        return self._best_action(scores), self._normalize(scores)

    @staticmethod
    def _normalize(scores: dict[str, float]) -> dict[str, float]:
        best_score = max(scores.values())
        if best_score == -math.inf:
            raise NoPredictionError(
                "Cannot normalize probabilities because no action has a finite MAP score"
            )
        weights = {
            action: math.exp(score - best_score) for action, score in scores.items()
        }
        total = sum(weights.values())
        return {action: weight / total for action, weight in weights.items()}

    def explain(self, features: Sequence[str]) -> dict[str, object]:
        """Show the prior, nine CPT lookups, MAP log-score, and posterior per action."""
        scores = self.log_scores(features)
        probabilities = self._normalize(scores)
        prediction = self._best_action(scores)
        action_details = {}
        for action in ACTIONS:
            likelihoods = {
                SENSOR_COLUMNS[index]: self.tables[index][value][action]
                for index, value in enumerate(features)
            }
            action_details[action] = {
                "prior": self.priors[action],
                "likelihoods": likelihoods,
                "map_log_score": scores[action],
                "posterior": probabilities[action],
            }
        return {
            "features": dict(zip(SENSOR_COLUMNS, features, strict=True)),
            "prediction": prediction,
            "actions": action_details,
        }

    def _require_fitted(self) -> None:
        if not self.tables:
            raise RuntimeError("Fit the Naive Bayes model before prediction")


def predict_action(
    model: CategoricalNaiveBayes,
    distances: Sequence[float],
    smell_angle: float,
) -> str:
    if len(distances) != 8:
        raise ValueError(f"Expected 8 IR distances, got {len(distances)}")
    features = encode_sensors((*distances, smell_angle))
    return model.predict(features)


def apply_action(robot: object, action: str) -> None:
    """Execute exactly one of the assignment's four WASD commands."""
    if action == "F":
        robot.move(5)
    elif action == "B":
        robot.move(-5)
    elif action == "L":
        robot.turn(-5)
    elif action == "R":
        robot.turn(5)
    else:
        raise ValueError(f"Unknown action {action!r}")
