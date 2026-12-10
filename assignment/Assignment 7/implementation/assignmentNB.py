#!/usr/bin/env python3
"""Run the Assignment 7 categorical Naive Bayes robot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

from motion_metrics import NEAR_FOOD_DISTANCE, EpisodeMotionMetrics
from naive_bayes import (
    CategoricalNaiveBayes,
    SMELL_CENTER_HALF_WIDTH,
    TrainingDataError,
    apply_action,
    encode_sensors,
    read_examples,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_HISTORY = ROOT / "data" / "history_all.csv"
CONTROLLER_VERSION = "categorical_nb_direct_map_assignment_bins_v22"


class ConfinementTracker:
    """Count 72-action windows spent within five units without eating."""

    def __init__(self, position: tuple[float, float], foods: int = 0) -> None:
        self.positions = deque([position], maxlen=73)
        self.foods = foods
        self.windows = 0
        self.current_streak = 0
        self.longest_streak = 0

    def record(self, position: tuple[float, float], foods: int) -> None:
        if foods != self.foods:
            self.positions.clear()
            self.current_streak = 0
            self.foods = foods
        self.positions.append(position)
        confined = len(self.positions) == 73 and all(
            math.dist(self.positions[0], previous) <= 5.0 + 1e-9
            for previous in self.positions
        )
        if confined:
            self.windows += 1
            self.current_streak += 1
            self.longest_streak = max(self.longest_streak, self.current_streak)
        else:
            self.current_streak = 0


def validate_start_position(
    position: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    map_size: tuple[float, float],
    robot_size: tuple[float, float] = (20, 20),
) -> None:
    """Reject an invalid evaluation start before the simulation begins."""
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_RUN_HISTORY,
        help="WASD history used to fit the model (default: data/history_all.csv)",
    )
    parser.add_argument(
        "--m-estimate-weight",
        "--prior-weight",
        dest="m_estimate_weight",
        type=float,
        default=1.0,
        help="lecture m-estimate weight (m >= 1; default: 1; --prior-weight is an alias)",
    )
    parser.add_argument(
        "--simulation-hz",
        type=int,
        default=240,
        help="simulator updates per second (default: 240)",
    )
    parser.add_argument("--actions", type=int, default=5000, help="number of robot actions")
    parser.add_argument("--seed", type=int, default=11, help="seed for simulator randomness")
    parser.add_argument(
        "--random-food", action="store_true", help="randomize the initial food position using the seed"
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
        "--metrics-output",
        type=Path,
        default=None,
        help="optionally append a machine-readable run summary to this JSONL file",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="print robot progress every N actions (0 disables progress lines)",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.m_estimate_weight) or args.m_estimate_weight < 1:
        parser.error("--m-estimate-weight must be a finite number of at least 1")
    if args.progress_every < 0:
        parser.error("--progress-every cannot be negative")
    if args.actions < 1:
        parser.error("--actions must be at least 1")
    if not 20 <= args.simulation_hz <= 240:
        parser.error("--simulation-hz must be between 20 and 240")
    if args.start_position is not None and not all(
        math.isfinite(value) for value in args.start_position
    ):
        parser.error("--start-position values must be finite")
    return args


def run(args: argparse.Namespace) -> None:
    data_path = args.data.expanduser().resolve()
    if args.actions < 1:
        raise SystemExit("--actions must be at least 1")

    try:
        examples = read_examples(data_path)
        model = CategoricalNaiveBayes(m_estimate_weight=args.m_estimate_weight).fit(examples)
    except (TrainingDataError, ValueError) as exc:
        raise SystemExit(f"Cannot start the Naive Bayes robot: {exc}") from exc

    print(
        "Fitted categorical Naive Bayes",
        json.dumps(
            {
                "dataset": str(data_path),
                "rows": model.row_count,
                "class_counts": model.class_counts,
                "m_estimate_weight": model.m_estimate_weight,
                "smell_center_half_width": SMELL_CENTER_HALF_WIDTH,
                "cpt_features": 9,
                "actions": args.actions,
                "decision_method": "direct_map",
                "controller": CONTROLLER_VERSION,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    dataset_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    metrics_path = args.metrics_output.expanduser().resolve() if args.metrics_output else None
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    started_at = time.monotonic()

    # The starter loads its map and theme from paths relative to its directory.
    os.chdir(ROOT)

    # This script owns its CLI; let Kivy ignore the already-parsed arguments.
    os.environ["KIVY_NO_ARGS"] = "1"
    from kivy.config import Config

    Config.set("graphics", "maxfps", str(args.simulation_hz))

    from kivy.app import App
    from kivy.clock import Clock
    from pysimbotlib.core import PySimbotApp, Robot
    from pysimbotlib.core.config import ROBOT_START_POS, SIMBOTMAP_SIZE

    start_position = tuple(args.start_position or ROBOT_START_POS)
    random.seed(args.seed)

    class NaiveBayesRobot(Robot):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.actions_taken = 0
            self.action_counts = Counter()
            self.observations_seen = set()
            self.progress_events = []
            self.motion = EpisodeMotionMetrics()
            self.model = model
            self.confinement = None
            self.first_food_action = None
            self.initial_food_overlap = None
            self.food_respawn_overlaps = 0
            self.foods_eaten_while_overlapping = 0

        def update(self):
            if self.actions_taken >= args.actions:
                return
            # These trackers collect diagnostics only; they never feed the model.
            if self.confinement is None:
                self.confinement = ConfinementTracker((self.x, self.y), self.eat_count)
                self.initial_food_overlap = self._get_overlap_objective() is not None
            position_before = (self.x, self.y)
            heading_before = self._direction
            foods_before = self.eat_count
            distances = self.distance()
            angle = self.smell()
            features = encode_sensors((*distances, angle))
            report_progress = args.progress_every and (
                (self.actions_taken + 1) % args.progress_every == 0
            )
            if report_progress:
                map_action, posterior = self.model.predict_with_proba(features)
            else:
                map_action = self.model.predict(features)
            action = map_action

            # Simulator coordinates below are used only for run diagnostics;
            # the model has already selected its action from the nine sensors.
            food_distance = math.dist(self.center, self._sm.objectives[0].center)
            food_overlaps_before = self._get_overlap_objective() is not None
            apply_action(self, action)
            self.actions_taken += 1
            food_eaten = self.eat_count > foods_before
            self.motion.record_step(action, food_distance, food_eaten=food_eaten)
            if food_eaten:
                if self.first_food_action is None:
                    self.first_food_action = self.actions_taken
                if food_overlaps_before:
                    self.foods_eaten_while_overlapping += 1
                if self._get_overlap_objective() is not None:
                    self.food_respawn_overlaps += 1
            self.confinement.record((self.x, self.y), self.eat_count)
            self.action_counts[action] += 1
            self.observations_seen.add(features)
            if report_progress:
                event = {
                    "actions": self.actions_taken,
                    "position_before": [round(value, 2) for value in position_before],
                    "heading_before_degrees": round(heading_before, 2),
                    "position": [round(self.x, 2), round(self.y, 2)],
                    "heading_degrees": round(self._direction, 2),
                    "foods": self.eat_count,
                    "collisions": self.collision_count,
                    "motion": self.motion.summary(),
                    "confined_windows": self.confinement.windows,
                    "action": action,
                    "action_counts": dict(self.action_counts),
                    "unique_sensor_states": len(self.observations_seen),
                    "ir_readings": [round(float(value), 3) for value in distances],
                    "smell_angle": round(float(angle), 3),
                    "posterior": posterior,
                }
                self.progress_events.append(event)
                print(
                    "SIMULATION_PROGRESS " + json.dumps(event, sort_keys=True),
                    flush=True,
                )

    def report_result(simbot):
        robot = simbot.robots[0]
        result = {
            "run_id": run_id,
            "controller": CONTROLLER_VERSION,
            "seed": args.seed,
            "dataset": str(data_path),
            "dataset_sha256": dataset_hash,
            "training_rows": model.row_count,
            "class_counts": model.class_counts,
            "m_estimate_weight": model.m_estimate_weight,
            "smell_center_half_width": SMELL_CENTER_HALF_WIDTH,
            "decision_method": "direct_map",
            "simulation_hz": args.simulation_hz,
            "start_position": list(start_position),
            "random_food": args.random_food,
            "food_start": list(food_start),
            "actions": robot.actions_taken,
            "requested_actions": args.actions,
            "foods": robot.eat_count,
            "collisions": robot.collision_count,
            "near_food_distance": NEAR_FOOD_DISTANCE,
            "motion": robot.motion.summary(),
            "first_food_action": robot.first_food_action,
            "initial_food_overlap": robot.initial_food_overlap,
            "food_respawn_overlaps": robot.food_respawn_overlaps,
            "foods_eaten_while_overlapping": robot.foods_eaten_while_overlapping,
            "confined_windows": robot.confinement.windows if robot.confinement else 0,
            "longest_confinement_streak": robot.confinement.longest_streak if robot.confinement else 0,
            "foods_per_1000_actions": round(
                robot.eat_count * 1000 / robot.actions_taken, 6
            ) if robot.actions_taken else 0.0,
            "collisions_per_1000_actions": round(
                robot.collision_count * 1000 / robot.actions_taken, 6
            ) if robot.actions_taken else 0.0,
            "position": [round(robot.x, 2), round(robot.y, 2)],
            "heading_degrees": round(robot._direction, 2),
            "action_counts": dict(robot.action_counts),
            "unique_sensor_states": len(robot.observations_seen),
            "elapsed_seconds": round(time.monotonic() - started_at, 3),
            "progress": robot.progress_events,
        }
        if metrics_path is not None:
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, sort_keys=True) + "\n")
        print(
            "SIMULATION_RESULT " + json.dumps(result, sort_keys=True),
            flush=True,
        )
        if metrics_path is not None:
            print(f"Run metrics saved to {metrics_path}", flush=True)
        Clock.schedule_once(lambda _dt: App.get_running_app().stop(), 0)

    app = PySimbotApp(
        robot_cls=NaiveBayesRobot,
        num_robots=1,
        map_path=str(ROOT / "maps" / "default_map.kv"),
        max_tick=args.actions + 1,
        interval=1 / args.simulation_hz,
        theme="default",
        simulation_forever=False,
        customfn_after_simulation=report_result,
        robot_start_pos=start_position,
    )
    try:
        validate_start_position(
            start_position,
            [(obs.x, obs.y, obs.width, obs.height) for obs in app.simbot.obstacles],
            SIMBOTMAP_SIZE,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.random_food:
        app.simbot.change_objective_pos(app.simbot.objectives[0])
    food_start = tuple(app.simbot.objectives[0].pos)
    app.run()


if __name__ == "__main__":
    run(parse_args())
