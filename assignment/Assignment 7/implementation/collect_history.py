#!/usr/bin/env python3
"""Record separate, uniquely named WASD demonstration sessions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from naive_bayes import (
    action_from_command,
    encode_sensors,
)


ROOT = Path(__file__).resolve().parent
BASE_COLUMNS = tuple(f"ir{index}" for index in range(8)) + ("angle", "turn", "move")
SCRIPTED_POLICY_VERSION = "sensor_guided_reverse_escape_script_v28"
OBSTACLE_ESCAPE_THRESHOLD = 10
OBSTACLE_RELEASE_THRESHOLD = 15
REVERSE_TRIGGER_THRESHOLD = 15
REVERSE_CLEARANCE_THRESHOLD = 15
REVERSE_ESCAPE_ACTIONS = 1
FOOD_TURN_THRESHOLD = 90
SCRIPTED_FOOD_TURN_THRESHOLD = 30
ESCAPE_FORWARD_ACTIONS = 3
MAX_ESCAPE_TURNS = 36
FUZZY_TEACHER_VERSION = "a2_membership_single_action_v2"
A7_BINNED_TEACHER_VERSION = "a7_binned_rule_teacher_v2"


def write_session(
    history: Sequence[Sequence[object]],
    output_dir: Path,
    run_id: str,
    episode: int,
    collection_mode: str = "manual",
) -> tuple[Path | None, int, int]:
    """Write the WASD rows from one episode and count unsupported shortcuts."""
    if len(history) < 2 or tuple(history[0]) != BASE_COLUMNS:
        return None, 0, 0

    accepted_rows = []
    ignored_actions = 0
    for action_index, row in enumerate(history[1:]):
        if len(row) != len(BASE_COLUMNS):
            raise ValueError(f"Unexpected history row with {len(row)} values")
        try:
            action_from_command(row[9], row[10])
        except (TypeError, ValueError):
            ignored_actions += 1
            continue
        accepted_rows.append((action_index, row))

    if not accepted_rows:
        return None, 0, ignored_actions

    session_id = f"{run_id}-{episode:04d}"
    path = output_dir / f"history_{session_id}.csv"
    columns = BASE_COLUMNS + ("collection_mode", "session_id", "action_index")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for action_index, row in accepted_rows:
            writer.writerow([*row, collection_mode, session_id, action_index])
    return path, len(accepted_rows), ignored_actions


def count_recorded_actions(history: Sequence[Sequence[object]]) -> Counter[str]:
    """Count supported action labels in one raw simulator history."""
    counts: Counter[str] = Counter()
    if len(history) < 2 or tuple(history[0]) != BASE_COLUMNS:
        return counts
    for row in history[1:]:
        if len(row) != len(BASE_COLUMNS):
            continue
        try:
            counts[action_from_command(row[9], row[10])] += 1
        except (TypeError, ValueError):
            continue
    return counts


def count_sensor_states(history: Sequence[Sequence[object]]) -> int:
    """Count distinct encoded sensor readings with supported WASD labels."""
    states = set()
    if len(history) < 2 or tuple(history[0]) != BASE_COLUMNS:
        return 0
    for row in history[1:]:
        if len(row) != len(BASE_COLUMNS):
            continue
        try:
            action_from_command(row[9], row[10])
            states.add(encode_sensors([float(value) for value in row[:9]]))
        except (TypeError, ValueError):
            continue
    return len(states)


def manual_action_limit_reached(
    history: Sequence[Sequence[object]], action_limit: int
) -> bool:
    """Return whether a manual session contains the requested valid actions."""
    if action_limit <= 0:
        return False
    return sum(count_recorded_actions(history).values()) >= action_limit


def collection_complete(
    recorded_actions: int, requested_actions: int, *, interrupted: bool = False
) -> bool:
    """Require at least one recording and any requested action count."""
    return not interrupted and recorded_actions > 0 and (
        requested_actions == 0 or recorded_actions >= requested_actions
    )


def build_collection_mode(args: argparse.Namespace, start_position: Sequence[float]) -> str:
    """Include the settings that affect a scripted session's action labels."""
    start_label = "_".join(f"{float(value):g}" for value in start_position)
    if not args.scripted_actions:
        return "manual" if args.start_position is None else f"manual_start_{start_label}"

    policy_name = getattr(args, "scripted_policy", "sensor-guided")
    if policy_name == "sensor-guided":
        mode = (
            f"{SCRIPTED_POLICY_VERSION}_food_turn_{args.food_turn_threshold:g}"
            f"_seed_{args.scripted_seed}_start_{start_label}"
        )
    elif policy_name == "sensor-rule-binned":
        mode = (
            f"{A7_BINNED_TEACHER_VERSION}_seed_{args.scripted_seed}"
            f"_start_{start_label}"
        )
    else:
        mode = (
            f"{FUZZY_TEACHER_VERSION}_{policy_name}"
            f"_seed_{args.scripted_seed}_start_{start_label}"
        )
    heading = float(getattr(args, "start_heading", 0.0))
    if heading:
        mode += f"_heading_{heading:g}"
    return mode + ("_random_food" if args.randomize_food else "")


def choose_sensor_guided_action(
    distances: Sequence[float],
    food_angle: float,
    food_turn_threshold: float = FOOD_TURN_THRESHOLD,
) -> str:
    """Choose one of the four assignment actions from current sensor readings."""
    if len(distances) != 8:
        raise ValueError(f"Expected 8 distance readings, got {len(distances)}")
    if not math.isfinite(food_angle):
        raise ValueError("Food bearing must be finite")
    if not math.isfinite(food_turn_threshold) or not 0 <= food_turn_threshold <= 180:
        raise ValueError("Food turn threshold must be between 0 and 180 degrees")

    front = min(float(distances[index]) for index in (0, 1, 7))
    rear = min(float(distances[index]) for index in (3, 4, 5))
    front_right = float(distances[1])
    front_left = float(distances[7])
    right = float(distances[2])
    left = float(distances[6])

    if front < REVERSE_TRIGGER_THRESHOLD and rear >= REVERSE_CLEARANCE_THRESHOLD:
        return "s"

    if front < OBSTACLE_ESCAPE_THRESHOLD:
        if front_right < front_left:
            return "a"
        if front_left < front_right:
            return "d"
        if left > right:
            return "a"
        if right > left:
            return "d"
        return "a"

    if food_angle < -food_turn_threshold:
        return "a"
    if food_angle > food_turn_threshold:
        return "d"
    return "w"


class SensorGuidedPolicy:
    """Follow food bearing and hold an obstacle escape turn until clear."""

    def __init__(
        self, food_turn_threshold: float = SCRIPTED_FOOD_TURN_THRESHOLD
    ) -> None:
        if not math.isfinite(food_turn_threshold) or not 0 <= food_turn_threshold <= 180:
            raise ValueError("Food turn threshold must be between 0 and 180 degrees")
        self.food_turn_threshold = food_turn_threshold
        self.escape_turn: str | None = None
        self.escape_turn_steps = 0
        self.forward_steps_remaining = 0
        self.reverse_steps_remaining = 0

    def choose_action(self, distances: Sequence[float], food_angle: float) -> str:
        if len(distances) != 8:
            raise ValueError(f"Expected 8 distance readings, got {len(distances)}")
        if not math.isfinite(food_angle):
            raise ValueError("Food bearing must be finite")

        front = min(float(distances[index]) for index in (0, 1, 7))
        rear = min(float(distances[index]) for index in (3, 4, 5))
        if self.escape_turn is not None:
            if front >= OBSTACLE_RELEASE_THRESHOLD:
                self.escape_turn = None
                self.escape_turn_steps = 0
                self.forward_steps_remaining = ESCAPE_FORWARD_ACTIONS - 1
                return "w"
            if self.escape_turn_steps >= MAX_ESCAPE_TURNS:
                self.escape_turn = "d" if self.escape_turn == "a" else "a"
                self.escape_turn_steps = 0
            self.escape_turn_steps += 1
            return self.escape_turn

        if self.forward_steps_remaining:
            if front >= OBSTACLE_ESCAPE_THRESHOLD:
                self.forward_steps_remaining -= 1
                return "w"
            self.forward_steps_remaining = 0

        if self.reverse_steps_remaining:
            if rear >= REVERSE_CLEARANCE_THRESHOLD:
                self.reverse_steps_remaining -= 1
                if self.reverse_steps_remaining == 0:
                    left = min(float(distances[6]), float(distances[7]))
                    right = min(float(distances[1]), float(distances[2]))
                    if left > right:
                        self.escape_turn = "a"
                    elif right > left:
                        self.escape_turn = "d"
                    else:
                        self.escape_turn = "a"
                    self.escape_turn_steps = 1
                    return self.escape_turn
                return "s"
            self.reverse_steps_remaining = 0

        if front < REVERSE_TRIGGER_THRESHOLD and rear >= REVERSE_CLEARANCE_THRESHOLD:
            self.reverse_steps_remaining = REVERSE_ESCAPE_ACTIONS
            return "s"

        if front < OBSTACLE_ESCAPE_THRESHOLD:
            left = min(float(distances[6]), float(distances[7]))
            right = min(float(distances[1]), float(distances[2]))
            if left > right:
                self.escape_turn = "a"
            elif right > left:
                self.escape_turn = "d"
            else:
                self.escape_turn = "a"
            self.escape_turn_steps = 1
            return self.escape_turn

        return choose_sensor_guided_action(
            distances, food_angle, self.food_turn_threshold
        )


class FuzzyTeacherPolicy:
    """A2-inspired fuzzy teacher using only A7's four supported actions."""

    DISTANCE_CENTERS = {"C": 5.0, "N": 17.5, "M": 37.5, "F": 62.5, "L": 87.5}
    SMELL_CENTERS = {
        "C": 0.0,
        "L": -32.5,
        "R": 32.5,
        "A": -67.5,
        "Z": 67.5,
        # A7 merges far-left and far-right into B; do not invent a direction.
        "B": 0.0,
    }
    ACTION_KEYS = {"F": "w", "B": "s", "L": "a", "R": "d"}

    def __init__(
        self, representation: str = "continuous", *, escape_memory: bool = False
    ) -> None:
        if representation not in {"continuous", "assignment-bins"}:
            raise ValueError("Fuzzy representation must be continuous or assignment-bins")
        self.representation = representation
        self.escape_memory = escape_memory
        self.escape_turn: str | None = None
        self.escape_steps = 0
        self.forward_steps_remaining = 0

    @staticmethod
    def _unit(value: float) -> float:
        return max(0.0, min(1.0, value))

    def choose_action(self, distances: Sequence[float], food_angle: float) -> str:
        """Return exactly one supported action using current IR and smell only."""
        if len(distances) != 8:
            raise ValueError(f"Expected 8 distance readings, got {len(distances)}")
        if not math.isfinite(food_angle):
            raise ValueError("Food bearing must be finite")
        values = tuple(float(value) for value in distances)
        encoded = encode_sensors((*values, float(food_angle)))

        if self.representation == "assignment-bins":
            values = tuple(self.DISTANCE_CENTERS[value] for value in encoded[:8])
            food_angle = self.SMELL_CENTERS[encoded[8]]

        if self.escape_memory:
            escape_action = self._escape_action(values, food_angle)
            if escape_action is not None:
                return escape_action

        far = tuple(self._unit(value / 60.0) for value in values)
        near = tuple(1.0 - value for value in far)
        # IR0 decides whether the straight path is open. Diagonal readings
        # choose an escape direction after the center path is blocked; treating
        # every close diagonal ray as a blocked front caused left/right chatter.
        front_clear = far[0]
        front_blocked = 1.0 - front_clear
        left_clear = min(far[6], far[7])
        right_clear = min(far[1], far[2])
        rear_clear = min(far[3], far[4], far[5])

        # Keep steering gradual around small bearings; the 10° deadband is a
        # teacher tuning choice, separate from the assignment's ±10° center edge.
        food_left = self._unit(((-food_angle) - 10.0) / 45.0)
        food_right = self._unit((food_angle - 10.0) / 45.0)

        scores = {
            "F": front_clear * (1.0 - 0.55 * max(food_left, food_right)),
            # Back out only when the center and both front-diagonal sectors are
            # close, while the rear sensors report some clearance.
            "B": min(front_blocked, rear_clear, near[1], near[7]),
            "L": max(
                1.15 * front_blocked * left_clear,
                1.2 * front_clear * food_left,
                0.1 * front_blocked * food_left,
            ),
            "R": max(
                1.15 * front_blocked * right_clear,
                1.2 * front_clear * food_right,
                0.1 * front_blocked * food_right,
            ),
        }
        return max(("F", "B", "L", "R"), key=scores.__getitem__)

    def _escape_action(self, distances: Sequence[float], food_angle: float) -> str | None:
        """Hold a fuzzy obstacle-escape turn until it clears, then move through."""
        if self.forward_steps_remaining and distances[0] >= 25:
            self.forward_steps_remaining -= 1
            return "F"
        self.forward_steps_remaining = 0

        if self.escape_turn is not None:
            clearance = (
                min(distances[1], distances[2])
                if self.escape_turn == "L"
                else min(distances[6], distances[7])
            )
            if clearance >= 35:
                self.escape_turn = None
                self.escape_steps = 0
                self.forward_steps_remaining = 2
                return "F"
            if self.escape_steps >= 36:
                self.escape_turn = "R" if self.escape_turn == "L" else "L"
                self.escape_steps = 0
            self.escape_steps += 1
            return self.escape_turn

        if distances[0] < 25 or min(distances[1], distances[7]) < 12:
            left_clear = min(distances[6], distances[7])
            right_clear = min(distances[1], distances[2])
            if left_clear > right_clear + 5:
                self.escape_turn = "L"
            elif right_clear > left_clear + 5:
                self.escape_turn = "R"
            else:
                self.escape_turn = "R" if food_angle > 10 else "L"
            self.escape_steps = 1
            return self.escape_turn
        return None

    def choose_key(self, distances: Sequence[float], food_angle: float) -> str:
        """Map the selected assignment action onto the simulator's WASD key."""
        return self.ACTION_KEYS[self.choose_action(distances, food_angle)]


class A7BinnedRuleTeacher:
    """Memoryless demonstrator that reads exactly the nine categorical NB inputs."""

    ACTION_KEYS = {"F": "w", "B": "s", "L": "a", "R": "d"}
    DISTANCE_RANK = {"C": 0, "N": 1, "M": 2, "F": 3, "L": 4}

    def choose_action(self, distances: Sequence[float], food_angle: float) -> str:
        features = encode_sensors((*distances, food_angle))
        ranks = tuple(self.DISTANCE_RANK[value] for value in features[:8])
        smell = features[8]

        front = min(ranks[index] for index in (0, 1, 7))
        left = min(ranks[6], ranks[7])
        right = min(ranks[1], ranks[2])
        rear = min(ranks[index] for index in (3, 4, 5))

        if smell == "B":
            # This bin joins both far-side bearings. Turning the same way is
            # learnable from the binned state and avoids clearance-driven chatter.
            return "R"

        if front <= 1:
            if rear >= 3 and max(left, right) <= 1:
                return "B"
            if left != right:
                return "L" if left > right else "R"
            return "L" if smell in {"L", "A"} else "R"

        if smell == "A":
            return "L"
        if smell == "Z":
            return "R"
        # C, L, and R are the center and moderate-bearing bins. Moving forward
        # in these bins avoids turning in place for small heading errors.
        return "F"

    def choose_key(self, distances: Sequence[float], food_angle: float) -> str:
        """Map the four assignment actions to the simulator's WASD key handler."""
        return self.ACTION_KEYS[self.choose_action(distances, food_angle)]


def scripted_policy(args: argparse.Namespace):
    """Build the requested data-collection teacher, never a runtime controller."""
    if args.scripted_policy == "sensor-guided":
        return SensorGuidedPolicy(args.food_turn_threshold)
    if args.scripted_policy == "fuzzy-continuous":
        return FuzzyTeacherPolicy("continuous")
    if args.scripted_policy == "fuzzy-binned":
        return FuzzyTeacherPolicy("assignment-bins")
    if args.scripted_policy == "sensor-rule-binned":
        return A7BinnedRuleTeacher()
    if args.scripted_policy == "fuzzy-escape":
        return FuzzyTeacherPolicy("continuous", escape_memory=True)
    raise ValueError(f"Unknown scripted policy {args.scripted_policy!r}")


def append_jsonl(path: Path, record: dict[str, object]) -> None:
    """Append one compact collection result to a JSON Lines file."""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def validate_start_position(
    position: Sequence[float],
    obstacles: Sequence[Sequence[float]],
    map_size: Sequence[float],
    robot_size: Sequence[float] = (20, 20),
) -> None:
    """Reject starts outside the map or overlapping a map obstacle."""
    x, y = (float(value) for value in position)
    width, height = (float(value) for value in robot_size)
    map_width, map_height = (float(value) for value in map_size)
    if not (0 <= x <= map_width - width and 0 <= y <= map_height - height):
        raise ValueError("Start position places the robot outside the map")

    for obstacle_x, obstacle_y, obstacle_width, obstacle_height in obstacles:
        overlaps_x = x < obstacle_x + obstacle_width and x + width > obstacle_x
        overlaps_y = y < obstacle_y + obstacle_height and y + height > obstacle_y
        if overlaps_x and overlaps_y:
            raise ValueError(
                f"Start position ({x:g}, {y:g}) overlaps an obstacle; choose a clear area"
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "sessions")
    parser.add_argument(
        "--ticks",
        type=int,
        default=4000,
        help="ticks per episode (about 67 seconds at 60 ticks/second)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="episodes to run before closing the collector",
    )
    parser.add_argument(
        "--scripted-actions",
        type=int,
        default=0,
        help="issue this many automated teacher actions per episode (0 keeps manual WASD)",
    )
    parser.add_argument(
        "--scripted-policy",
        choices=(
            "sensor-guided", "fuzzy-continuous", "fuzzy-binned",
            "sensor-rule-binned", "fuzzy-escape",
        ),
        default="sensor-guided",
        help="teacher for automated collection; every mode emits only F/B/L/R",
    )
    parser.add_argument(
        "--action-interval",
        type=float,
        default=0.03,
        help="seconds between scripted WASD actions (default: 0.03)",
    )
    parser.add_argument(
        "--food-turn-threshold",
        type=float,
        default=SCRIPTED_FOOD_TURN_THRESHOLD,
        help=(
            "turn toward food when its bearing exceeds this absolute angle "
            f"(scripted-collection default: {SCRIPTED_FOOD_TURN_THRESHOLD:g} degrees)"
        ),
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="print scripted-run progress every N actions (0 disables progress lines)",
    )
    parser.add_argument(
        "--scripted-seed",
        type=int,
        default=11,
        help="random seed for scripted collection and randomized food placement",
    )
    parser.add_argument(
        "--randomize-food",
        action="store_true",
        help="place food at a seeded valid position before scripted collection",
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=None,
        help="JSONL run log (default: collection_metrics.jsonl in the output directory)",
    )
    parser.add_argument(
        "--action-limit",
        type=int,
        default=0,
        help="stop a manual episode after this many supported WASD actions (0 keeps the tick limit)",
    )
    parser.add_argument(
        "--start-position",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="robot start position in map units (default: simulator start)",
    )
    parser.add_argument(
        "--start-heading",
        type=float,
        default=0.0,
        help="robot heading in degrees for each episode (default: 0)",
    )
    args = parser.parse_args(argv)
    if args.ticks < 2:
        parser.error("--ticks must be at least 2")
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.scripted_actions < 0:
        parser.error("--scripted-actions cannot be negative")
    if args.action_limit < 0:
        parser.error("--action-limit cannot be negative")
    if args.scripted_actions and args.action_limit:
        parser.error("--action-limit is for manual collection; do not combine it with --scripted-actions")
    if args.randomize_food and not args.scripted_actions:
        parser.error("--randomize-food requires --scripted-actions")
    if not math.isfinite(args.action_interval) or args.action_interval <= 0:
        parser.error("--action-interval must be a finite positive number")
    if not math.isfinite(args.food_turn_threshold) or not 0 <= args.food_turn_threshold <= 180:
        parser.error("--food-turn-threshold must be between 0 and 180 degrees")
    if args.progress_every < 0:
        parser.error("--progress-every cannot be negative")
    if args.start_position is not None and not all(
        math.isfinite(value) for value in args.start_position
    ):
        parser.error("--start-position values must be finite")
    if not math.isfinite(args.start_heading) or not 0 <= args.start_heading < 360:
        parser.error("--start-heading must be in [0, 360)")
    return args


def run(args: argparse.Namespace) -> None:
    if args.ticks < 2:
        raise SystemExit("--ticks must be at least 2")
    if args.episodes < 1:
        raise SystemExit("--episodes must be at least 1")
    if args.scripted_actions < 0:
        raise SystemExit("--scripted-actions cannot be negative")
    if args.action_limit < 0:
        raise SystemExit("--action-limit cannot be negative")
    if args.scripted_actions and args.action_limit:
        raise SystemExit("--action-limit is for manual collection; do not combine it with --scripted-actions")
    if not math.isfinite(args.action_interval) or args.action_interval <= 0:
        raise SystemExit("--action-interval must be a finite positive number")
    if not math.isfinite(args.food_turn_threshold) or not 0 <= args.food_turn_threshold <= 180:
        raise SystemExit("--food-turn-threshold must be between 0 and 180 degrees")
    if args.start_position is not None and not all(
        math.isfinite(value) for value in args.start_position
    ):
        raise SystemExit("--start-position values must be finite")
    if not math.isfinite(args.start_heading) or not 0 <= args.start_heading < 360:
        raise SystemExit("--start-heading must be in [0, 360)")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.metrics_output.expanduser().resolve() if args.metrics_output else output_dir / "collection_metrics.jsonl"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    os.chdir(ROOT)

    # This script owns its CLI; let Kivy ignore the already-parsed arguments.
    os.environ["KIVY_NO_ARGS"] = "1"
    from kivy.config import Config
    from kivy import __version__ as kivy_version

    Config.set("graphics", "maxfps", "60")

    from kivy.app import App
    from kivy.clock import Clock
    from pysimbotlib.core import PySimbotApp
    from pysimbotlib.core.config import ROBOT_START_POS, SIMBOTMAP_SIZE

    start_position = tuple(args.start_position or ROBOT_START_POS)
    collection_mode = build_collection_mode(args, start_position)
    policy_version = (
        A7_BINNED_TEACHER_VERSION
        if args.scripted_policy == "sensor-rule-binned"
        else FUZZY_TEACHER_VERSION
        if args.scripted_policy.startswith("fuzzy-")
        else SCRIPTED_POLICY_VERSION
    )
    if args.scripted_actions:
        random.seed(args.scripted_seed)
    if args.scripted_actions:
        print(
            f"Collecting {args.episodes} scripted episode(s), up to {args.ticks} ticks each; "
            f"{policy_version}/{args.scripted_policy} will issue up to "
            f"{args.scripted_actions} WASD actions per episode.",
            flush=True,
        )
    else:
        print(
            f"Collecting {args.episodes} manual episode(s), up to {args.ticks} ticks each. "
            "Click the map area, then press W/A/S/D; only key presses are recorded. "
            + (f"Each episode ends after {args.action_limit} supported actions." if args.action_limit else ""),
            flush=True,
        )

    demo_state = {
        "episode": 0,
        "sent": 0,
        "counts": Counter(),
        "history": [],
        "end_scheduled": False,
        "episode_started_at": None,
        "policy": None,
        "food_start": [],
        "finished": False,
    }
    collection_started_at = time.monotonic()
    saved_episodes: set[int] = set()

    def prepare_episode(simbot):
        demo_state["episode"] = simbot.simulation_count + 1
        demo_state["sent"] = 0
        demo_state["counts"] = Counter()
        demo_state["history"] = []
        demo_state["end_scheduled"] = False
        demo_state["episode_started_at"] = time.monotonic()
        demo_state["policy"] = scripted_policy(args) if args.scripted_actions else None
        if simbot.robots:
            simbot.robots[0].turn(args.start_heading)
        app.simbotMap.enable_wasd_control = True
        if args.randomize_food:
            for objective in simbot.objectives:
                simbot.change_objective_pos(objective)
        demo_state["food_start"] = [list(objective.pos) for objective in simbot.objectives]

    def save_session(simbot, *, interrupted=False):
        if simbot.simulation_count == 0 or simbot.simulation_count in saved_episodes:
            return
        history = getattr(simbot, "history", [])
        if args.scripted_actions:
            history = [BASE_COLUMNS, *demo_state["history"]]
        counts = count_recorded_actions(history)
        path, saved_actions, ignored_actions = write_session(
            history,
            output_dir,
            run_id,
            simbot.simulation_count,
            collection_mode,
        )
        if path is None:
            print(
                f"Skipped episode {simbot.simulation_count}: no supported actions were captured "
                f"({ignored_actions} unsupported shortcuts ignored)",
                flush=True,
            )
        else:
            print(
                f"Saved {saved_actions} action samples to {path}; "
                f"ignored {ignored_actions} unsupported shortcuts; mode={collection_mode}",
                flush=True,
            )
        if args.scripted_actions and demo_state["sent"] < args.scripted_actions:
            print(
                f"WARNING: incomplete scripted session; requested {args.scripted_actions} "
                f"actions, sent {demo_state['sent']}",
                flush=True,
            )
        print(
            "Action counts (F/B/L/R): "
            + str({action: counts[action] for action in ("F", "B", "L", "R")}),
            flush=True,
        )
        robot = simbot.robots[0] if simbot.robots else None
        if args.scripted_actions:
            print(
                f"Scripted actions sent: {demo_state['sent']}/{args.scripted_actions}; "
                f"counts={dict(demo_state['counts'])}",
                flush=True,
            )
            if robot:
                print(
                    f"Robot pose: start={start_position}; final=({robot.x:.1f}, {robot.y:.1f}); "
                    f"heading={robot._direction:.1f} degrees",
                    flush=True,
                )
                print(
                    f"Simulator outcomes: foods={simbot.eat_count}; "
                    f"collisions={robot.collision_count}",
                    flush=True,
                )
        append_jsonl(
            metrics_path,
            {
                "run_id": run_id,
                "episode": simbot.simulation_count,
                "collection_mode": collection_mode,
                "policy": policy_version if args.scripted_actions else "manual",
                "policy_parameters": (
                    {
                        "teacher": args.scripted_policy,
                        **(
                            {
                                "obstacle_escape_threshold": OBSTACLE_ESCAPE_THRESHOLD,
                                "obstacle_release_threshold": OBSTACLE_RELEASE_THRESHOLD,
                                "food_turn_threshold_degrees": args.food_turn_threshold,
                                "escape_forward_actions": ESCAPE_FORWARD_ACTIONS,
                                "max_escape_turns": MAX_ESCAPE_TURNS,
                                "reverse_trigger_threshold": REVERSE_TRIGGER_THRESHOLD,
                                "reverse_clearance_threshold": REVERSE_CLEARANCE_THRESHOLD,
                                "reverse_escape_actions": REVERSE_ESCAPE_ACTIONS,
                            }
                            if args.scripted_policy == "sensor-guided"
                            else {
                                "input_representation": "eight_ir_bins_plus_smell_bin",
                                "temporal_memory": False,
                                "far_smell_bin": "fixed right turn; the assignment bin merges both rear sides",
                                "reverse_rule": "front C/N, rear at least F, and both sides no clearer than N",
                            }
                            if args.scripted_policy == "sensor-rule-binned"
                            else {
                                "representation": args.scripted_policy,
                                "fuzzy_scale_distance": 60,
                                "food_bearing_deadband_degrees": 10,
                                "food_bearing_shoulder_degrees": 45,
                                "escape_memory": args.scripted_policy == "fuzzy-escape",
                                "escape_clearance": 35 if args.scripted_policy == "fuzzy-escape" else None,
                            }
                        ),
                        "randomize_food_at_start": args.randomize_food,
                    }
                    if args.scripted_actions
                    else None
                ),
                "data_source": "scripted_wasd_handler" if args.scripted_actions else "human_keyboard",
                "python_version": platform.python_version(),
                "kivy_version": kivy_version,
                "seed": args.scripted_seed if args.scripted_actions else None,
                "start_position": list(start_position),
                "start_heading_degrees": args.start_heading,
                "food_start": demo_state["food_start"],
                "tick_limit": args.ticks,
                "requested_actions": args.scripted_actions or args.action_limit or None,
                "action_interval_seconds": args.action_interval if args.scripted_actions else None,
                "actions_recorded": saved_actions,
                "actions_sent": demo_state["sent"] if args.scripted_actions else saved_actions,
                "complete": collection_complete(
                    saved_actions, args.scripted_actions or args.action_limit,
                    interrupted=interrupted,
                ),
                "interrupted": interrupted,
                "action_counts": {action: counts[action] for action in ("F", "B", "L", "R")},
                "unique_sensor_states": count_sensor_states(history),
                "foods": simbot.eat_count,
                "collisions": robot.collision_count if robot else None,
                "final_position": [round(robot.x, 2), round(robot.y, 2)] if robot else None,
                "heading_degrees": round(robot._direction, 2) if robot else None,
                "session_file": path.name if path else None,
                "session_sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path else None,
                "elapsed_seconds": round(
                    time.monotonic() - (demo_state["episode_started_at"] or collection_started_at),
                    3,
                ),
            },
        )
        saved_episodes.add(simbot.simulation_count)
        print(f"Run metrics saved to {metrics_path}", flush=True)
        if interrupted:
            return
        if simbot.simulation_count >= args.episodes:
            demo_state["finished"] = True
            simbot.simulation_forever = False
            app.simbotMap.enable_wasd_control = False
            Clock.schedule_once(lambda _dt: App.get_running_app().stop(), 0)
        elif args.action_limit:
            app.simbotMap.enable_wasd_control = True

    app = PySimbotApp(
        enable_wasd_control=True,
        save_wasd_history=False,
        robot_start_pos=start_position,
        max_tick=args.ticks,
        simulation_forever=args.episodes > 1,
        customfn_before_simulation=prepare_episode,
        customfn_after_simulation=save_session,
    )
    app.bind(on_stop=lambda _app: save_session(app.simbot, interrupted=True))
    try:
        validate_start_position(
            start_position,
            [(obs.x, obs.y, obs.width, obs.height) for obs in app.simbot.obstacles],
            SIMBOTMAP_SIZE,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args.scripted_actions:
        if app.simbotMap._keyboard:
            app.simbotMap._keyboard.unbind(
                on_key_down=app.simbotMap._on_keyboard_down
            )

        def run_sensor_demo(_dt):
            if demo_state["finished"]:
                return False
            simbot = app.simbot
            if simbot.simulation_count == 0 or not simbot.robots:
                return True

            if demo_state["episode"] != simbot.simulation_count:
                demo_state["episode"] = simbot.simulation_count
                demo_state["sent"] = 0
                demo_state["counts"] = Counter()
                demo_state["history"] = []
                demo_state["end_scheduled"] = False
                demo_state["episode_started_at"] = time.monotonic()
                demo_state["policy"] = scripted_policy(args)
                app.simbotMap.enable_wasd_control = True
            if demo_state["sent"] >= args.scripted_actions:
                if not demo_state["end_scheduled"]:
                    app.simbotMap.enable_wasd_control = False
                    simbot.iteration = simbot.max_tick - 1
                    demo_state["end_scheduled"] = True
                return True

            robot = simbot.robots[0]
            distances = robot.distance()
            smell_angle = robot.smell()
            policy = demo_state["policy"]
            if isinstance(policy, (FuzzyTeacherPolicy, A7BinnedRuleTeacher)):
                key = policy.choose_key(distances, smell_angle)
            else:
                key = policy.choose_action(distances, smell_angle)
            history_length = len(simbot.history)
            app.simbotMap._on_keyboard_down(
                app.simbotMap._keyboard,
                (ord(key), key),
                key,
                [],
            )
            if len(simbot.history) <= history_length:
                raise RuntimeError(f"Scripted {key.upper()} action was not recorded")
            demo_state["history"].append(list(simbot.history[-1]))
            demo_state["counts"][key] += 1
            demo_state["sent"] += 1
            if args.progress_every and demo_state["sent"] % args.progress_every == 0:
                current_history = [BASE_COLUMNS, *demo_state["history"]]
                progress_counts = count_recorded_actions(current_history)
                print(
                    "COLLECTION_PROGRESS "
                    + json.dumps(
                        {
                            "episode": simbot.simulation_count,
                            "actions": demo_state["sent"],
                            "requested_actions": args.scripted_actions,
                            "position": [round(robot.x, 2), round(robot.y, 2)],
                            "heading_degrees": round(robot._direction, 2),
                            "foods": simbot.eat_count,
                            "collisions": robot.collision_count,
                            "action_counts": {
                                action: progress_counts[action] for action in ("F", "B", "L", "R")
                            },
                            "unique_sensor_states": count_sensor_states(current_history),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            return True

        Clock.schedule_interval(run_sensor_demo, args.action_interval)

    elif args.action_limit:
        keyboard = app.simbotMap._keyboard
        original_handler = app.simbotMap._on_keyboard_down

        def handle_manual_key(keyboard, keycode, text, modifiers):
            simbot = app.simbot
            if demo_state["finished"] or not simbot.robots or manual_action_limit_reached(
                getattr(simbot, "history", []), args.action_limit
            ):
                return True
            result = original_handler(keyboard, keycode, text, modifiers)
            if manual_action_limit_reached(
                getattr(simbot, "history", []), args.action_limit
            ):
                app.simbotMap.enable_wasd_control = False
                simbot.iteration = simbot.max_tick - 1
            return result

        if keyboard:
            keyboard.unbind(on_key_down=original_handler)
            keyboard.bind(on_key_down=handle_manual_key)

    app.run()


if __name__ == "__main__":
    run(parse_args())
