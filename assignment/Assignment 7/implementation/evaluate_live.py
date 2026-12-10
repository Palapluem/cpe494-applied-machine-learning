#!/usr/bin/env python3
"""Compare Naive Bayes models on repeatable simulator scenes without the GUI loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from assignmentNB import DEFAULT_RUN_HISTORY, ConfinementTracker, ROOT
from collect_history import validate_start_position
from motion_metrics import NEAR_FOOD_DISTANCE, EpisodeMotionMetrics
from naive_bayes import (
    SMELL_CENTER_HALF_WIDTH,
    CategoricalNaiveBayes,
    apply_action,
    encode_sensors,
    read_examples,
)


# These scenes are for diagnosis and model development, not a final holdout.
DEFAULT_SCENES = [
    {"seed": 4242, "start": [20, 560], "random_food": False},
    {"seed": 3907, "start": [340, 250], "random_food": False},
    {"seed": 1237, "start": [330, 500], "random_food": False},
    {"seed": 5203, "start": [680, 300], "random_food": False},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_RUN_HISTORY)
    parser.add_argument("--compare-data", type=Path, help="optional second training CSV")
    parser.add_argument(
        "--scenes", type=Path,
        help="JSON scenes with seed, start, random_food, and optional heading_degrees",
    )
    parser.add_argument("--actions", type=int, default=1500)
    parser.add_argument(
        "--m-estimate-weight", "--prior-weight", dest="m_estimate_weight",
        type=float, default=1.0,
        help="lecture m-estimate weight (m >= 1; --prior-weight is an alias)",
    )
    parser.add_argument("--output", type=Path, help="write the JSON report to this path")
    args = parser.parse_args()
    if args.actions < 1:
        parser.error("--actions must be at least 1")
    if not math.isfinite(args.m_estimate_weight) or args.m_estimate_weight < 1:
        parser.error("--m-estimate-weight must be a finite number of at least 1")
    return args


def load_scenes(path: Path | None) -> list[dict]:
    scenes = json.loads(path.read_text(encoding="utf-8")) if path else DEFAULT_SCENES
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("scenes must be a nonempty JSON array")
    for scene in scenes:
        if not isinstance(scene, dict) or type(scene.get("seed")) is not int:
            raise ValueError("each scene needs an integer seed")
        start = scene.get("start")
        if not isinstance(start, list) or len(start) != 2 or not all(
            type(value) in (int, float) and math.isfinite(value) for value in start
        ):
            raise ValueError("each scene needs a two-number start position")
        if not isinstance(scene.get("random_food", False), bool):
            raise ValueError("random_food must be true or false")
        heading = scene.get("heading_degrees", 0)
        if type(heading) not in (int, float) or not 0 <= heading < 360:
            raise ValueError("heading_degrees must be in [0, 360)")
    return scenes


def _scene_key(result: dict) -> tuple:
    """Identify matched starts without implying identical post-eat trajectories."""
    return (
        result["seed"], tuple(result["start"]), result["random_food"],
        result["start_heading_degrees"],
    )


def bootstrap_mean_ci(
    values: list[float], *, seed: int = 20261209, resamples: int = 10000
) -> list[float]:
    """Return a deterministic percentile interval for a bootstrap mean."""
    if not values:
        raise ValueError("bootstrap requires at least one paired result")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    if len(values) == 1:
        value = float(values[0])
        return [value, value]
    rng = random.Random(seed)
    size = len(values)
    means = sorted(
        sum(values[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(resamples)
    )
    lower = means[int(0.025 * resamples)]
    upper = means[min(resamples - 1, int(0.975 * resamples))]
    return [round(lower, 6), round(upper, 6)]


def summarize_results(results: list[dict]) -> dict:
    """Summarize each policy and paired deltas over the supplied scenes."""
    groups: dict[str, list[dict]] = {}
    order = []
    for result in results:
        name = result["dataset"]
        if name not in groups:
            groups[name] = []
            order.append(name)
        groups[name].append(result)

    summaries = {}
    for name in order:
        rows = groups[name]
        actions = [row["actions"] for row in rows]
        foods = [row["foods"] for row in rows]
        collisions = [row["collisions"] for row in rows]
        food_per_1000 = [
            food * 1000 / count for food, count in zip(foods, actions, strict=True)
        ]
        hit_per_1000 = [
            hit * 1000 / count for hit, count in zip(collisions, actions, strict=True)
        ]
        summaries[name] = {
            "scenes": len(rows),
            "actions_per_scene": sorted(set(actions)),
            "foods_total": sum(foods),
            "foods_mean": round(statistics.mean(foods), 6),
            "foods_sd": round(statistics.stdev(foods), 6) if len(foods) > 1 else 0.0,
            "eat_rate_per_1000_mean": round(statistics.mean(food_per_1000), 6),
            "collisions_total": sum(collisions),
            "collisions_mean": round(statistics.mean(collisions), 6),
            "collisions_sd": round(statistics.stdev(collisions), 6) if len(collisions) > 1 else 0.0,
            "hit_rate_per_1000_mean": round(statistics.mean(hit_per_1000), 6),
            "max_collision_action_streak": max(
                row["longest_collision_action_streak"] for row in rows
            ),
            "scenes_with_food_after_halfway": sum(
                any(action > row["actions"] / 2 for action in row["food_actions"])
                for row in rows
            ),
            "scenes_with_pose_cycle": sum(row["first_pose_cycle"] is not None for row in rows),
            "scenes_with_long_stationary_tail": sum(
                row["stationary_tail_actions"] >= row["actions"] / 2 for row in rows
            ),
            "mean_distance_traveled": round(
                statistics.mean(row["distance_traveled"] for row in rows), 3
            ),
            "mean_confined_windows": round(
                statistics.mean(row["confined_windows"] for row in rows), 3
            ),
        }

    comparisons = []
    if len(order) > 1:
        baseline_name = order[0]
        baseline = {_scene_key(row): row for row in groups[baseline_name]}
        for candidate_name in order[1:]:
            candidate = {_scene_key(row): row for row in groups[candidate_name]}
            if baseline.keys() != candidate.keys():
                raise ValueError("paired datasets do not contain the same scene keys")
            keys = list(baseline)
            metrics = ("foods", "collisions", "distance_traveled", "confined_windows")
            deltas = {
                metric: [candidate[key][metric] - baseline[key][metric] for key in keys]
                for metric in metrics
            }
            comparisons.append({
                "baseline": baseline_name,
                "candidate": candidate_name,
                "paired_scenes": len(keys),
                "candidate_minus_baseline": {
                    metric: {
                        "mean": round(statistics.mean(values), 6),
                        "sd": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
                        "bootstrap_95pct_ci": bootstrap_mean_ci(
                            values, seed=20261209 + metric_index
                        ),
                    }
                    for metric_index, (metric, values) in enumerate(deltas.items())
                },
            })
    return {"by_dataset": summaries, "paired_comparisons": comparisons}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluation_provenance(scenes: list[dict]) -> dict:
    """Hash the code, map, and exact scene manifest used by this run."""
    files = (
        ROOT / "evaluate_live.py",
        ROOT / "naive_bayes.py",
        ROOT / "assignmentNB.py",
        ROOT / "collect_history.py",
        ROOT / "combine_histories.py",
        ROOT / "motion_metrics.py",
        ROOT / "pysimbotlib" / "core" / "App.py",
        ROOT / "pysimbotlib" / "core" / "Robot.py",
        ROOT / "pysimbotlib" / "core" / "Simbot.py",
        ROOT / "pysimbotlib" / "core" / "config.py",
        ROOT / "maps" / "default_map.kv",
        ROOT / "requirements_macos.txt",
        ROOT / "requirements_windows.txt",
        ROOT / "requirements_ML_assignment.txt",
    )
    sources = {str(path.relative_to(ROOT)): _file_sha256(path) for path in files if path.is_file()}
    manifest = json.dumps(scenes, sort_keys=True, separators=(",", ":")).encode()
    import kivy

    return {
        "source_sha256": sources,
        "scene_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "kivy": kivy.__version__,
        "pairing_note": (
            "Policies share seed, start, heading, and initial food placement. "
            "Food respawn random streams may diverge after policies eat different numbers of foods."
        ),
    }


def evaluate(args: argparse.Namespace) -> dict:
    scenes = load_scenes(args.scenes)
    profiles = [args.data]
    if args.compare_data:
        profiles.append(args.compare_data)
    models = []
    for path in profiles:
        path = path.expanduser().resolve()
        examples = read_examples(path)
        model = CategoricalNaiveBayes(m_estimate_weight=args.m_estimate_weight).fit(examples)
        models.append((path, hashlib.sha256(path.read_bytes()).hexdigest(), model))

    # These are the original simulator's Kivy objects and physics; only its
    # timed GUI loop is bypassed to make paired experiments faster.
    os.chdir(ROOT)
    os.environ["KIVY_NO_ARGS"] = "1"
    from pysimbotlib.core import PySimbotApp, Robot
    from pysimbotlib.core.config import SIMBOTMAP_SIZE

    app = PySimbotApp(robot_cls=Robot, num_robots=1, max_tick=args.actions + 1)
    sim = app.simbot
    initial_food = tuple(sim.objectives[0].pos)
    obstacles = [(obs.x, obs.y, obs.width, obs.height) for obs in sim.obstacles]
    checkpoints = {(args.actions * quarter + 3) // 4 for quarter in range(1, 5)}
    results = []
    for scene in scenes:
        start = tuple(scene["start"])
        start_heading = scene.get("heading_degrees", 0)
        validate_start_position(start, obstacles, SIMBOTMAP_SIZE)
        for path, digest, model in models:
            if sim.robots:
                sim._remove_all_robots_from_map()
            sim.iteration = 0
            sim.robot_start_pos = start
            sim.objectives[0].pos = initial_food
            random.seed(scene["seed"])
            if scene.get("random_food", False):
                sim.change_objective_pos(sim.objectives[0])
            food_start = list(sim.objectives[0].pos)
            sim.process(0)
            robot = sim.robots[0]
            robot.turn(start_heading)
            initial_food_overlap = robot._get_overlap_objective() is not None
            food_respawn_overlaps = 0
            foods_eaten_while_overlapping = 0
            tracker = ConfinementTracker(tuple(robot.pos), robot.eat_count)
            motion = EpisodeMotionMetrics()
            actions = Counter()
            food_actions = []
            seen_poses = {(*robot.pos, robot._direction): 0}
            action_trace = []
            first_pose_cycle = None
            distance_traveled = 0.0
            last_translation_action = 0
            cumulative_counts = []
            collision_streak = 0
            longest_collision_action_streak = 0
            began = time.monotonic()
            for index in range(1, args.actions + 1):
                position = tuple(robot.pos)
                features = encode_sensors((*robot.distance(), robot.smell()))
                action = model.predict(features)
                if first_pose_cycle is None:
                    action_trace.append(action)
                foods_before = robot.eat_count
                collisions_before = robot.collision_count
                food_distance = math.dist(robot.center, sim.objectives[0].center)
                overlap_before = robot._get_overlap_objective() is not None
                apply_action(robot, action)
                food_eaten = robot.eat_count > foods_before
                motion.record_step(action, food_distance, food_eaten=food_eaten)
                if food_eaten:
                    food_actions.append(index)
                    seen_poses.clear()
                    if overlap_before:
                        foods_eaten_while_overlapping += 1
                    if robot._get_overlap_objective() is not None:
                        food_respawn_overlaps += 1
                if first_pose_cycle is None:
                    # Between eats, direct MAP gives the same command at an exact repeated pose.
                    pose = (*robot.pos, robot._direction)
                    previous_tick = seen_poses.setdefault(pose, index)
                    if previous_tick < index:
                        first_pose_cycle = {
                            "after_action": previous_tick,
                            "period_actions": index - previous_tick,
                            "foods_before_cycle": robot.eat_count,
                            "first_commands": action_trace[previous_tick:min(index, previous_tick + 12)],
                        }
                actions[action] += 1
                if robot.collision_count > collisions_before:
                    collision_streak += 1
                    longest_collision_action_streak = max(
                        longest_collision_action_streak, collision_streak
                    )
                else:
                    collision_streak = 0
                next_position = tuple(robot.pos)
                if next_position != position:
                    last_translation_action = index
                distance_traveled += math.dist(position, next_position)
                tracker.record(next_position, robot.eat_count)
                if index in checkpoints:
                    cumulative_counts.append({
                        "actions": index, "foods": robot.eat_count, "collisions": robot.collision_count,
                    })
            results.append({
                "dataset": str(path), "dataset_sha256": digest,
                "training_rows": model.row_count, "class_counts": model.class_counts,
                "seed": scene["seed"], "start": list(start),
                "random_food": scene.get("random_food", False), "food_start": food_start,
                "start_heading_degrees": start_heading,
                "actions": args.actions, "action_counts": dict(actions),
                "foods": robot.eat_count, "collisions": robot.collision_count,
                "longest_collision_action_streak": longest_collision_action_streak,
                "motion": motion.summary(),
                "cumulative_counts": cumulative_counts,
                "initial_food_overlap": initial_food_overlap,
                "food_respawn_overlaps": food_respawn_overlaps,
                "foods_eaten_while_overlapping": foods_eaten_while_overlapping,
                "first_food_action": food_actions[0] if food_actions else None,
                "food_actions": food_actions,
                "first_pose_cycle": first_pose_cycle,
                "distance_traveled": round(distance_traveled, 2),
                "stationary_tail_actions": args.actions - last_translation_action,
                "confined_windows": tracker.windows,
                "longest_confinement_streak": tracker.longest_streak,
                "position": [round(robot.x, 2), round(robot.y, 2)],
                "heading_degrees": round(robot._direction, 2),
                "elapsed_seconds": round(time.monotonic() - began, 3),
            })
    return {
        "m_estimate_weight": args.m_estimate_weight,
        "smell_center_half_width": SMELL_CENTER_HALF_WIDTH,
        "near_food_distance": NEAR_FOOD_DISTANCE, "results": results,
        "summary": summarize_results(results),
        "provenance": evaluation_provenance(scenes),
    }


if __name__ == "__main__":
    args = parse_args()
    output_path = args.output.expanduser().resolve() if args.output else None
    try:
        report = evaluate(args)
        output = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if output_path:
            output_path.write_text(output, encoding="utf-8")
        print(output, end="")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Live evaluation stopped: {exc}") from exc
