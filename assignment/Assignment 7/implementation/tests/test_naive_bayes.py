from __future__ import annotations

import csv
import contextlib
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from combine_histories import collection_mode_for, combine, coverage_summary
from assignmentNB import (
    ConfinementTracker,
    parse_args as parse_controller_args,
)
from collect_history import (
    A7BinnedRuleTeacher,
    BASE_COLUMNS,
    FuzzyTeacherPolicy,
    SensorGuidedPolicy,
    append_jsonl,
    build_collection_mode,
    choose_sensor_guided_action,
    collection_complete,
    count_recorded_actions,
    count_sensor_states,
    manual_action_limit_reached,
    parse_args,
    run as run_collector,
    validate_start_position,
    write_session,
)
from evaluate_offline import _score_predictions, evaluate, evaluate_grouped
from evaluate_live import load_scenes
from naive_bayes import (
    ACTIONS,
    ACTION_COMMANDS,
    CategoricalNaiveBayes,
    Example,
    TrainingDataError,
    action_from_command,
    apply_action,
    distance_bin,
    encode_sensors,
    predict_action,
    read_examples,
    smell_bin,
)
from pysimbotlib.core.Robot import Robot


def examples_by_action() -> list[Example]:
    features = {
        "F": ("L",) * 8 + ("C",),
        "B": ("C",) * 8 + ("B",),
        "L": ("N",) * 8 + ("A",),
        "R": ("F",) * 8 + ("Z",),
    }
    return [Example(features[action], action, f"train-{action}") for action in ACTIONS]


class CollectorTests(unittest.TestCase):
    def test_collection_completion_requires_data_and_requested_count(self):
        self.assertFalse(collection_complete(0, 0))
        self.assertFalse(collection_complete(0, 10))
        self.assertFalse(collection_complete(9, 10))
        self.assertTrue(collection_complete(10, 10))
        self.assertTrue(collection_complete(1, 0))
        self.assertFalse(collection_complete(1, 0, interrupted=True))
        self.assertFalse(collection_complete(10, 10, interrupted=True))

    def test_interrupted_collection_saves_current_episode_once(self):
        robot = SimpleNamespace(x=20, y=560, _direction=0, collision_count=0)
        history = [BASE_COLUMNS, [*([100] * 8), 0, 0, 5]]

        class FakeApp:
            def __init__(self, **kwargs):
                self.simbot = SimpleNamespace(
                    simulation_count=1, history=history, robots=[robot],
                    obstacles=[], eat_count=0,
                )
                self.simbotMap = SimpleNamespace()

            def bind(self, *, on_stop):
                self.on_stop = on_stop

            def run(self):
                self.on_stop(self)
                self.on_stop(self)

        previous_directory = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as temp, \
                    patch("pysimbotlib.core.PySimbotApp", FakeApp), \
                    contextlib.redirect_stdout(io.StringIO()):
                run_collector(parse_args(["--output-dir", temp]))
                sessions = list(Path(temp).glob("history_*.csv"))
                self.assertEqual(len(sessions), 1)
                with sessions[0].open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 1)
                metrics = Path(temp, "collection_metrics.jsonl").read_text().splitlines()
                self.assertEqual(len(metrics), 1)
                record = json.loads(metrics[0])
                self.assertTrue(record["interrupted"])
                self.assertFalse(record["complete"])
                self.assertEqual(record["actions_recorded"], 1)
        finally:
            os.chdir(previous_directory)

    def test_collector_defaults_to_one_manual_episode(self):
        args = parse_args([])
        self.assertEqual(args.ticks, 4000)
        self.assertEqual(args.episodes, 1)
        self.assertEqual(args.action_interval, 0.03)
        self.assertEqual(args.food_turn_threshold, 30)
        self.assertEqual(SensorGuidedPolicy().food_turn_threshold, 30)
        self.assertEqual(parse_controller_args([]).data.name, "history_all.csv")

    def test_scripted_collection_mode_records_steering_threshold(self):
        args = parse_args([
            "--scripted-actions", "1500", "--food-turn-threshold", "45",
            "--scripted-seed", "23", "--randomize-food", "--start-position", "340", "250",
        ])
        self.assertEqual(
            build_collection_mode(args, (340, 250)),
            "sensor_guided_reverse_escape_script_v28_food_turn_45_seed_23_start_340_250_random_food",
        )

    def test_combiner_preserves_or_infers_known_collection_provenance(self):
        self.assertEqual(
            collection_mode_for(Path(__file__).resolve().parents[1] / "data/history_from_a4.csv", {}),
            "previous_assignment",
        )
        self.assertEqual(
            collection_mode_for(
                Path(__file__).resolve().parents[1] / "data/sessions/history_manual.csv", {}
            ),
            "manual",
        )
        self.assertEqual(
            collection_mode_for(Path("data/other/history.csv"), {"collection_mode": "scripted-v2"}),
            "scripted-v2",
        )
        self.assertEqual(
            collection_mode_for(Path("data/other/history.csv"), {}),
            "unspecified",
        )

    def test_collector_accepts_multiple_episodes(self):
        args = parse_args(["--ticks", "2400", "--episodes", "3"])
        self.assertEqual(args.ticks, 2400)
        self.assertEqual(args.episodes, 3)

    def test_collector_accepts_a_manual_action_limit(self):
        args = parse_args(["--action-limit", "200", "--ticks", "6000"])
        self.assertEqual(args.action_limit, 200)
        self.assertEqual(args.ticks, 6000)

    def test_collector_rejects_manual_limit_for_scripted_data(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--action-limit", "200", "--scripted-actions", "100"])

    def test_collector_accepts_sensor_guided_mode(self):
        args = parse_args(
            [
                "--scripted-actions", "300", "--action-interval", "0.12",
                "--scripted-seed", "7", "--start-position", "340", "250",
            ]
        )
        self.assertEqual(args.scripted_actions, 300)
        self.assertEqual(args.action_interval, 0.12)
        self.assertEqual(args.scripted_seed, 7)
        self.assertEqual(args.start_position, [340, 250])
        self.assertEqual(args.progress_every, 100)

    def test_collector_accepts_binned_fuzzy_teacher_and_heading(self):
        args = parse_args([
            "--scripted-actions", "600", "--scripted-policy", "fuzzy-binned",
            "--start-heading", "90",
        ])
        self.assertEqual(args.scripted_policy, "fuzzy-binned")
        self.assertEqual(args.start_heading, 90)
        mode = build_collection_mode(args, (20, 560))
        self.assertIn("a2_membership_single_action_v2_fuzzy-binned", mode)
        self.assertIn("_heading_90", mode)

    def test_collector_accepts_sensor_rule_teacher(self):
        args = parse_args([
            "--scripted-actions", "600", "--scripted-policy", "sensor-rule-binned",
            "--randomize-food", "--scripted-seed", "91",
        ])
        self.assertEqual(args.scripted_policy, "sensor-rule-binned")
        self.assertIn("a7_binned_rule_teacher_v2", build_collection_mode(args, (20, 560)))

    def test_collector_accepts_fuzzy_escape_teacher(self):
        args = parse_args(["--scripted-actions", "100", "--scripted-policy", "fuzzy-escape"])
        self.assertEqual(args.scripted_policy, "fuzzy-escape")

    def test_collector_rejects_invalid_start_heading(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--start-heading", "360"])

    def test_collector_can_randomize_food_only_for_scripted_runs(self):
        args = parse_args(["--scripted-actions", "200", "--randomize-food"])
        self.assertTrue(args.randomize_food)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--randomize-food"])

    def test_collection_metrics_append_one_json_object_per_line(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "logs" / "metrics.jsonl"
            append_jsonl(path, {"actions": 10})
            append_jsonl(path, {"actions": 20})
            with path.open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            self.assertEqual(rows, [{"actions": 10}, {"actions": 20}])

    def test_controller_reports_progress_every_thousand_actions_by_default(self):
        args = parse_controller_args([])
        self.assertEqual(args.progress_every, 1000)
        self.assertEqual(parse_controller_args(["--progress-every", "250"]).progress_every, 250)

    def test_controller_accepts_seed_start_and_metrics_path(self):
        args = parse_controller_args(
            ["--seed", "23", "--start-position", "340", "250", "--metrics-output", "run.jsonl", "--random-food"]
        )
        self.assertEqual(args.seed, 23)
        self.assertEqual(args.start_position, [340.0, 250.0])
        self.assertEqual(args.metrics_output, Path("run.jsonl"))
        self.assertTrue(args.random_food)
        self.assertFalse(parse_controller_args([]).random_food)

    def test_controller_defaults_to_the_assignment_history(self):
        args = parse_controller_args([])
        history_dir = Path(__file__).resolve().parents[1] / "data"
        self.assertEqual(args.data, history_dir / "history_all.csv")
        recorded_history = parse_controller_args(["--data", "data/history_all.csv"])
        self.assertEqual(recorded_history.data, Path("data/history_all.csv"))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_controller_args(["--policy", "assisted"])

    def test_controller_exposes_only_assignment_action_selection(self):
        for option in ("--recovery-assist", "--center-half-width"):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_controller_args([option])

    def test_live_controller_uses_lecture_m_estimate_weight(self):
        args = parse_controller_args([])
        self.assertEqual(args.m_estimate_weight, 1.0)
        self.assertEqual(
            parse_controller_args(["--m-estimate-weight", "2"]).m_estimate_weight,
            2.0,
        )
        self.assertEqual(
            parse_controller_args(["--prior-weight", "3"]).m_estimate_weight,
            3.0,
        )
        for value in ("0.99", "0", "nan", "inf"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_controller_args(["--m-estimate-weight", value])

    def test_live_controller_rejects_legacy_alpha_option(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_controller_args(["--alpha", "1"])

    def test_controller_speed_option_defaults_to_240_hz_and_accepts_60(self):
        self.assertEqual(parse_controller_args([]).simulation_hz, 240)
        self.assertEqual(
            parse_controller_args(["--simulation-hz", "60"]).simulation_hz,
            60,
        )

    def test_controller_rejects_unsupported_simulation_rate(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_controller_args(["--simulation-hz", "241"])

    def test_controller_rejects_negative_progress_interval(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_controller_args(["--progress-every", "-1"])

    def test_collector_rejects_nonpositive_episode_count(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--episodes", "0"])

    def test_writer_keeps_wasd_and_ignores_diagonal_shortcuts(self):
        readings = [50] * 8 + [0]
        history = [
            BASE_COLUMNS,
            readings + [0, 5],
            readings + [-5, 5],
            readings + [0, -5],
            readings + [-5, 0],
            readings + [5, 5],
            readings + [5, 0],
        ]
        self.assertEqual(
            count_recorded_actions(history),
            {"F": 1, "B": 1, "L": 1, "R": 1},
        )
        self.assertFalse(manual_action_limit_reached(history[:4], 4))
        self.assertTrue(manual_action_limit_reached(history[:7], 4))
        self.assertFalse(manual_action_limit_reached(history, 0))
        with tempfile.TemporaryDirectory() as temp:
            path, saved, ignored = write_session(
                history, Path(temp), "run", 3
            )
            self.assertEqual((saved, ignored), (4, 2))
            self.assertEqual(path.name, "history_run-0003.csv")
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["action_index"] for row in rows], ["0", "2", "3", "5"])
            self.assertEqual([row["session_id"] for row in rows], ["run-0003"] * 4)
            self.assertEqual({row["collection_mode"] for row in rows}, {"manual"})

    def test_sensor_guided_policy_uses_food_bearing_and_safe_clearance(self):
        clear = [100] * 8
        self.assertEqual(choose_sensor_guided_action(clear, -120), "a")
        self.assertEqual(choose_sensor_guided_action(clear, 120), "d")
        self.assertEqual(choose_sensor_guided_action(clear, 45), "w")
        self.assertEqual(choose_sensor_guided_action(clear, 0), "w")
        self.assertEqual(choose_sensor_guided_action(clear, 30, 45), "w")
        self.assertEqual(choose_sensor_guided_action(clear, 60, 45), "d")
        front_blocked_rear_clear = [5, 100, 100, 100, 80, 100, 100, 100]
        self.assertEqual(choose_sensor_guided_action(front_blocked_rear_clear, 0), "s")
        with self.assertRaises(ValueError):
            choose_sensor_guided_action(clear, 0, 181)

    def test_sensor_guided_policy_holds_escape_turn_and_moves_after_clearance(self):
        policy = SensorGuidedPolicy(food_turn_threshold=45)
        blocked = [4, 8, 100, 5, 5, 5, 20, 8]
        first = policy.choose_action(blocked, 0)
        self.assertIn(first, {"a", "d"})
        self.assertEqual(policy.choose_action(blocked, 90), first)

        clear = [30] * 8
        self.assertEqual(policy.choose_action(clear, 90), "w")
        self.assertEqual(policy.choose_action(clear, 90), "w")
        self.assertEqual(policy.choose_action(clear, 90), "w")
        self.assertEqual(policy.choose_action(clear, 90), "d")

        blocked_front = [4, 8, 90, 90, 80, 90, 90, 8]
        self.assertEqual(choose_sensor_guided_action(blocked_front, 0), "s")
        blocked_front_and_rear = [5, 8, 90, 90, 5, 90, 90, 8]
        self.assertEqual(choose_sensor_guided_action(blocked_front_and_rear, 0), "a")
        self.assertEqual(choose_sensor_guided_action(blocked_front_and_rear, 1), "a")
        close_front = [9, 35, 100, 100, 100, 100, 100, 80]
        self.assertEqual(choose_sensor_guided_action(close_front, 0), "s")
        close_diagonal = [20, 10, 90, 90, 90, 90, 90, 40]
        self.assertEqual(choose_sensor_guided_action(close_diagonal, 30), "s")
        close_diagonal_other_side = [20, 40, 90, 90, 90, 90, 90, 10]
        self.assertEqual(choose_sensor_guided_action(close_diagonal_other_side, -30), "s")

    def test_sensor_guided_reverse_escape_runs_a_bounded_safe_burst(self):
        policy = SensorGuidedPolicy()
        near_wall = [10, 100, 100, 100, 80, 100, 100, 100]
        self.assertEqual(policy.choose_action(near_wall, 0), "s")
        self.assertEqual(policy.choose_action(near_wall, 0), "a")
        self.assertEqual(policy.choose_action([100] * 8, 0), "w")
        passing_obstacle = [100, 100, 20, 90, 100, 90, 100, 100]
        self.assertEqual(choose_sensor_guided_action(passing_obstacle, 45), "w")

        target_behind = [60, 60, 24, 100, 100, 100, 100, 60]
        self.assertEqual(choose_sensor_guided_action(target_behind, 155), "d")
        blocked_forward_path = [5, 8, 100, 100, 5, 100, 100, 40]
        self.assertEqual(choose_sensor_guided_action(blocked_forward_path, 0), "a")

    def test_fuzzy_teacher_uses_only_four_assignment_actions(self):
        policy = FuzzyTeacherPolicy()
        clear = [100.0] * 8
        self.assertEqual(policy.choose_action(clear, 0), "F")
        self.assertEqual(policy.choose_action(clear, -90), "L")
        self.assertEqual(policy.choose_action(clear, 90), "R")
        self.assertEqual(policy.choose_key(clear, 0), "w")
        self.assertEqual(policy.choose_key(clear, -90), "a")
        self.assertEqual(policy.choose_key(clear, 90), "d")

    def test_fuzzy_teacher_turns_away_from_side_obstacles(self):
        policy = FuzzyTeacherPolicy()
        right_blocked = [0.0, 0.0, 0.0, 100.0, 100.0, 100.0, 100.0, 100.0]
        left_blocked = [0.0, 100.0, 100.0, 100.0, 100.0, 100.0, 0.0, 0.0]
        self.assertEqual(policy.choose_action(right_blocked, 0), "L")
        self.assertEqual(policy.choose_action(left_blocked, 0), "R")

    def test_open_center_path_keeps_food_steering_when_diagonal_ray_is_close(self):
        policy = FuzzyTeacherPolicy()
        clear_center = [100.0, 23.0, 100.0, 56.0, 45.0, 35.0, 27.0, 54.0]
        self.assertEqual(policy.choose_action(clear_center, 38.0), "R")

    def test_fuzzy_teacher_reverses_when_front_and_sides_are_blocked(self):
        policy = FuzzyTeacherPolicy()
        blocked = [0.0, 0.0, 0.0, 100.0, 100.0, 100.0, 0.0, 0.0]
        self.assertEqual(policy.choose_action(blocked, 0), "B")

    def test_fuzzy_escape_holds_a_turn_until_clear_then_moves_forward(self):
        policy = FuzzyTeacherPolicy("continuous", escape_memory=True)
        blocked_right = [22.0, 2.0, 2.0, 16.0, 100.0, 44.0, 42.0, 100.0]
        still_blocked = [32.0, 3.0, 1.0, 12.0, 100.0, 47.0, 41.0, 88.0]
        clear_side = [50.0, 60.0, 60.0, 100.0, 100.0, 100.0, 100.0, 100.0]
        self.assertEqual(policy.choose_action(blocked_right, 40), "L")
        self.assertEqual(policy.choose_action(still_blocked, 45), "L")
        self.assertEqual(policy.choose_action(clear_side, 45), "F")
        self.assertEqual(policy.choose_action(clear_side, 45), "F")
        self.assertEqual(policy.choose_action(clear_side, 45), "F")

    def test_binned_fuzzy_teacher_is_deterministic_within_each_nb_state(self):
        policy = FuzzyTeacherPolicy("assignment-bins")
        self.assertEqual(policy.SMELL_CENTERS["C"], 0.0)
        self.assertEqual(policy.SMELL_CENTERS["L"], -32.5)
        self.assertEqual(policy.SMELL_CENTERS["R"], 32.5)
        first = [5.0, 9.0, 10.0, 24.0, 25.0, 49.0, 50.0, 74.0]
        second = [0.0, 0.0, 24.9, 10.1, 49.9, 25.1, 74.9, 50.1]
        self.assertEqual(encode_sensors((*first, 30)), encode_sensors((*second, 30)))
        self.assertEqual(policy.choose_action(first, 30), policy.choose_action(second, 30))

    def test_a7_rule_teacher_is_deterministic_within_all_assignment_bins(self):
        policy = A7BinnedRuleTeacher()
        first = [5.0, 9.0, 10.0, 24.0, 25.0, 49.0, 50.0, 74.0]
        second = [0.0, 0.0, 24.9, 10.1, 49.9, 25.1, 74.9, 50.1]
        self.assertEqual(encode_sensors((*first, 30)), encode_sensors((*second, 34)))
        self.assertEqual(policy.choose_action(first, 30), policy.choose_action(second, 34))
        self.assertEqual(policy.choose_action([100.0] * 8, 120), "R")
        self.assertEqual(policy.choose_action([100.0] * 8, -120), "R")

    def test_a7_rule_teacher_uses_backward_only_when_escape_sides_are_blocked(self):
        policy = A7BinnedRuleTeacher()
        trapped_front = [5.0, 5.0, 5.0, 100.0, 100.0, 100.0, 5.0, 5.0]
        retreat_margin = [15.0, 15.0, 15.0, 100.0, 100.0, 100.0, 15.0, 15.0]
        left_is_clear = [5.0, 5.0, 100.0, 100.0, 5.0, 100.0, 100.0, 100.0]
        self.assertEqual(policy.choose_action(trapped_front, 0), "B")
        self.assertEqual(policy.choose_action(retreat_margin, 0), "B")
        self.assertEqual(policy.choose_key(trapped_front, 0), "s")
        self.assertEqual(policy.choose_action(trapped_front, -120), "R")
        self.assertEqual(policy.choose_action(left_is_clear, 0), "L")
        self.assertEqual(policy.choose_action([100.0] * 8, -30), "F")
        self.assertEqual(policy.choose_action([100.0] * 8, 30), "F")
        self.assertEqual(policy.choose_action([100.0] * 8, -60), "L")
        self.assertEqual(policy.choose_action([100.0] * 8, 60), "R")
        self.assertEqual(policy.choose_action([100.0] * 8, 0), "F")

    def test_fuzzy_teacher_rejects_invalid_sensor_values(self):
        policy = FuzzyTeacherPolicy()
        with self.assertRaises(ValueError):
            policy.choose_action([100.0] * 7, 0)
        with self.assertRaises(ValueError):
            policy.choose_action([101.0] + [100.0] * 7, 0)

    def test_sensor_state_coverage_counts_only_supported_wasd_rows(self):
        readings = [50] * 8 + [0]
        history = [
            BASE_COLUMNS,
            readings + [0, 5],
            readings + [0, 5],
            readings + [5, 5],
        ]
        self.assertEqual(count_sensor_states(history), 1)

    def test_start_position_rejects_obstacle_overlap(self):
        obstacles = [(420, 100, 90, 70)]
        with self.assertRaisesRegex(ValueError, "overlaps an obstacle"):
            validate_start_position((480, 100), obstacles, (700, 600))
        validate_start_position((540, 80), obstacles, (700, 600))

    def test_writer_skips_empty_or_non_wasd_sessions(self):
        readings = [50] * 8 + [0]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.assertEqual(write_session([], folder, "run", 1), (None, 0, 0))
            result = write_session(
                [BASE_COLUMNS, readings + [5, 5]], folder, "run", 1
            )
            self.assertEqual(result, (None, 0, 1))
            self.assertEqual(list(folder.iterdir()), [])

    def test_writer_validates_all_rows_before_creating_file(self):
        readings = [50] * 8 + [0]
        history = [BASE_COLUMNS, readings + [0, 5], readings + [0]]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with self.assertRaisesRegex(ValueError, "Unexpected history row"):
                write_session(history, folder, "run", 1)
            self.assertEqual(list(folder.iterdir()), [])


class EncoderTests(unittest.TestCase):
    def test_distance_bin_edges(self):
        cases = [
            (0, "C"), (9.999, "C"), (10, "N"), (24.999, "N"),
            (25, "M"), (49.999, "M"), (50, "F"), (74.999, "F"),
            (75, "L"), (100, "L"),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(distance_bin(value), expected)

    def test_smell_sector_edges_and_sign(self):
        cases = [
            (-180, "B"), (-90, "B"), (-89.999, "A"), (-45, "A"),
            (-44.999, "L"), (-10.001, "L"), (-10, "C"), (10, "C"),
            (10.001, "R"),
            (44.999, "R"), (45, "Z"), (89.999, "Z"), (90, "B"), (180, "B"),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(smell_bin(value), expected)
        self.assertEqual(encode_sensors([0] * 8 + [10])[-1], "C")
        self.assertEqual(encode_sensors([0] * 8 + [10.001])[-1], "R")
        self.assertEqual(encode_sensors([0] * 8 + [-10])[-1], "C")
        self.assertEqual(encode_sensors([0] * 8 + [-10.001])[-1], "L")


class SimulatorConventionTests(unittest.TestCase):
    def test_left_and_right_actions_turn_toward_real_smell_bearing(self):
        cases = ((100.0, "L", -1.0), (-100.0, "R", 1.0))
        for target_y, action, sign in cases:
            with self.subTest(target_y=target_y, action=action):
                robot = SimpleNamespace(
                    center_x=0.0,
                    center_y=0.0,
                    _direction=0.0,
                    _sm=SimpleNamespace(
                        objectives=[SimpleNamespace(center_x=0.0, center_y=target_y)]
                    ),
                )
                initial_bearing = Robot.smell(robot)
                self.assertEqual(math.copysign(1.0, initial_bearing), sign)

                Robot.turn(robot, ACTION_COMMANDS[action][0])

                self.assertLess(abs(Robot.smell(robot)), abs(initial_bearing))

    def test_instructor_sensor_example_encoding(self):
        features = encode_sensors([5, 30, 15, 80, 60, 80, 80, 30, 30])
        self.assertEqual(features, ("C", "M", "N", "L", "F", "L", "L", "M", "R"))

    def test_first_pdf_training_row_encodes_and_maps_to_forward(self):
        raw_sensors = [
            100,
            46.56854249492384,
            100,
            32.42640687119281,
            20,
            32.42640687119277,
            20,
            32.42640687119277,
            46.73570458892837,
        ]
        self.assertEqual(
            encode_sensors(raw_sensors),
            ("L", "M", "L", "M", "N", "M", "N", "M", "Z"),
        )
        self.assertEqual(action_from_command(0, 5), "F")

    def test_rejects_nonfinite_and_out_of_range_sensors(self):
        for value in (-0.1, 100.1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                distance_bin(value)
        for value in (-180.1, 180.1, float("nan"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                smell_bin(value)
        with self.assertRaises(ValueError):
            encode_sensors([100] * 8)


class ModelTests(unittest.TestCase):
    def test_m_estimate_and_laplace_add_one_are_distinct(self):
        m_estimate = CategoricalNaiveBayes(m_estimate_weight=1)
        laplace = CategoricalNaiveBayes(m_estimate_weight=5)

        self.assertAlmostEqual(m_estimate._likelihood(3, 10, 5), (3 + 1 / 5) / 11)
        self.assertAlmostEqual(laplace._likelihood(3, 10, 5), (3 + 1) / 15)
        self.assertNotAlmostEqual(
            m_estimate._likelihood(3, 10, 5), laplace._likelihood(3, 10, 5)
        )

    def test_action_mapping_is_exact(self):
        for action, pair in ACTION_COMMANDS.items():
            with self.subTest(action=action):
                self.assertEqual(action_from_command(*pair), action)
        for pair in ((0, 7), (10, 0), (5, 5), (0.5, 5)):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                action_from_command(*pair)

    def test_tables_match_hand_counts_and_normalize(self):
        rows = examples_by_action()
        rows.append(Example(rows[0].features, "F", "train-F"))
        model = CategoricalNaiveBayes(m_estimate_weight=1).fit(rows)
        self.assertEqual(model.class_counts, {"F": 2, "B": 1, "L": 1, "R": 1})
        self.assertAlmostEqual(model.priors["F"], 2 / 5)
        self.assertAlmostEqual(model.tables[0]["L"]["F"], 11 / 15)
        self.assertAlmostEqual(model.tables[8]["C"]["F"], 13 / 18)
        for feature_index, table in enumerate(model.tables):
            for action in ACTIONS:
                self.assertAlmostEqual(sum(row[action] for row in table.values()), 1)

    def test_map_prediction_tie_and_probability_normalization(self):
        rows = examples_by_action()
        model = CategoricalNaiveBayes(m_estimate_weight=1).fit(rows)
        self.assertEqual(model.predict(rows[0].features), "F")

        same_features = tuple("M" for _ in range(8)) + ("C",)
        tie_model = CategoricalNaiveBayes(m_estimate_weight=1).fit(
            [Example(same_features, action) for action in ACTIONS]
        )
        self.assertEqual(tie_model.predict(same_features), "F")
        probabilities = tie_model.predict_proba(same_features)
        self.assertEqual(tie_model.predict_with_proba(same_features), ("F", probabilities))
        self.assertEqual(list(probabilities), list(ACTIONS))
        self.assertAlmostEqual(sum(probabilities.values()), 1)
        for value in probabilities.values():
            self.assertAlmostEqual(value, 0.25)

    def test_large_finite_m_estimate_weight_keeps_probabilities_normalized(self):
        rows = examples_by_action()
        model = CategoricalNaiveBayes(m_estimate_weight=1e308).fit(rows)
        action, posterior = model.predict_with_proba(rows[0].features)
        self.assertEqual(action, "F")
        self.assertEqual(posterior, dict.fromkeys(ACTIONS, 0.25))

    def test_posterior_matches_teacher_product_and_bayes_normalization(self):
        model = CategoricalNaiveBayes(m_estimate_weight=1).fit(examples_by_action())
        features = ("C", "M", "N", "L", "F", "L", "L", "M", "R")
        unnormalized = {}
        for action in ACTIONS:
            score = model.priors[action]
            for index, value in enumerate(features):
                score *= model.tables[index][value][action]
            unnormalized[action] = score

        evidence = sum(unnormalized.values())
        expected = {action: score / evidence for action, score in unnormalized.items()}
        actual = model.predict_proba(features)
        for action in ACTIONS:
            self.assertAlmostEqual(actual[action], expected[action])
        self.assertEqual(model.predict(features), max(unnormalized, key=unnormalized.get))

        explanation = model.explain(features)
        self.assertEqual(explanation["prediction"], model.predict(features))
        self.assertEqual(explanation["features"]["angle"], "R")
        for action in ACTIONS:
            details = explanation["actions"][action]
            self.assertEqual(len(details["likelihoods"]), 9)
            self.assertAlmostEqual(details["prior"], model.priors[action])
            self.assertAlmostEqual(details["posterior"], actual[action])
            manual_log_score = math.log(details["prior"]) + sum(
                math.log(value) for value in details["likelihoods"].values()
            )
            self.assertAlmostEqual(details["map_log_score"], manual_log_score)

    def test_missing_class_and_invalid_m_estimate_weight_fail_clearly(self):
        with self.assertRaisesRegex(TrainingDataError, "all four actions"):
            CategoricalNaiveBayes().fit(examples_by_action()[:3])
        for value in (0, 0.99, math.nan, math.inf):
            with self.subTest(m_estimate_weight=value), self.assertRaisesRegex(
                ValueError, "at least 1"
            ):
                CategoricalNaiveBayes(m_estimate_weight=value)
        model = CategoricalNaiveBayes(m_estimate_weight=1).fit(examples_by_action())
        unseen = tuple("M" for _ in range(8)) + ("C",)
        self.assertIn(model.predict(unseen), ACTIONS)
        self.assertAlmostEqual(sum(model.predict_proba(unseen).values()), 1.0)

    def test_action_calls_match_wasd_without_extra_move(self):
        class FakeRobot:
            def __init__(self):
                self.calls = []

            def turn(self, degree):
                self.calls.append(("turn", degree))

            def move(self, distance):
                self.calls.append(("move", distance))

        expected = {
            "F": [("move", 5)],
            "B": [("move", -5)],
            "L": [("turn", -5)],
            "R": [("turn", 5)],
        }
        for action, calls in expected.items():
            robot = FakeRobot()
            apply_action(robot, action)
            self.assertEqual(robot.calls, calls)

    def test_live_sensor_values_use_the_training_encoder(self):
        class RecordingModel:
            def __init__(self):
                self.features = None

            def predict(self, features):
                self.features = features
                return "L"

        model = RecordingModel()
        action = predict_action(model, [0, 10, 25, 50, 75, 9, 24, 49], -60)
        self.assertEqual(action, "L")
        self.assertEqual(model.features, ("C", "N", "M", "F", "L", "C", "N", "M", "A"))

class DataAndEvaluationTests(unittest.TestCase):
    def test_live_scenes_validate_seed_start_and_heading(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "scenes.json"
            path.write_text(json.dumps([{"seed": 23, "start": [20, 560], "random_food": True}]))
            self.assertEqual(load_scenes(path)[0]["seed"], 23)
            path.write_text(json.dumps([{"seed": True, "start": [20, 560]}]))
            with self.assertRaisesRegex(ValueError, "integer seed"):
                load_scenes(path)
            path.write_text('[{"seed": 23, "start": [NaN, 560]}]')
            with self.assertRaisesRegex(ValueError, "start position"):
                load_scenes(path)
            scene = {"seed": 23, "start": [20, 560], "heading_degrees": 355}
            path.write_text(json.dumps([scene]))
            self.assertEqual(load_scenes(path), [scene])
            for heading in (True, -5, 360, math.nan):
                with self.subTest(heading=heading):
                    path.write_text(json.dumps([{**scene, "heading_degrees": heading}]))
                    with self.assertRaisesRegex(ValueError, "heading_degrees"):
                        load_scenes(path)

    def test_balanced_accuracy_averages_only_actions_present_in_holdout(self):
        metrics = _score_predictions(["F", "F", "L"], ["F", "R", "L"])
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.75)
        self.assertEqual(metrics["supported_actions"], ["F", "L"])
        self.assertAlmostEqual(metrics["macro_f1"], 5 / 12)

    def test_confinement_detects_forward_backward_loop_and_resets_on_food(self):
        tracker = ConfinementTracker((0.0, 0.0))
        for index in range(72):
            tracker.record((5.0 if index % 2 == 0 else 0.0, 0.0), 0)
        self.assertEqual(tracker.windows, 1)
        tracker.record((5.0, 0.0), 0)
        self.assertEqual(tracker.longest_streak, 2)
        tracker.record((0.0, 0.0), 1)
        self.assertEqual(tracker.current_streak, 0)
        self.assertEqual(tracker.windows, 2)
        for index in range(72):
            tracker.record((float(index + 1), 0.0), 1)
        self.assertEqual(tracker.windows, 2)

    def test_coverage_summary_reports_action_balance_and_contexts(self):
        summary = coverage_summary(examples_by_action())
        self.assertEqual(summary["action_counts"], {"F": 1, "B": 1, "L": 1, "R": 1})
        self.assertEqual(summary["unique_sensor_states"], 4)
        self.assertEqual(summary["unique_state_action_pairs"], 4)
        self.assertEqual(summary["unique_states_by_action"], {"F": 1, "B": 1, "L": 1, "R": 1})

    def write_session(self, folder: Path, name: str, action: str, features: tuple[str, ...]):
        return self.write_session_rows(folder, name, action, [features])

    def write_session_rows(
        self,
        folder: Path,
        name: str,
        action: str,
        feature_rows: list[tuple[str, ...]],
    ):
        path = folder / name
        columns = [
            "ir7", "angle", "move", "ir0", "ir1", "ir2", "ir3",
            "ir4", "ir5", "ir6", "turn",
        ]
        reverse_bins = {"C": 0, "N": 10, "M": 25, "F": 50, "L": 75}
        commands = ACTION_COMMANDS[action]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for features in feature_rows:
                row = {
                    f"ir{index}": reverse_bins[features[index]]
                    for index in range(8)
                }
                row.update(
                    angle={"C": 0, "L": -30, "R": 30, "A": -60, "Z": 60, "B": 120}[features[8]],
                    turn=commands[0],
                    move=commands[1],
                )
                writer.writerow(row)
        return path

    def test_reads_columns_by_name_and_reports_bad_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = self.write_session(folder, "one.csv", "F", examples_by_action()[0].features)
            parsed = read_examples(path)
            self.assertEqual(parsed[0].action, "F")
            self.assertEqual(parsed[0].features, examples_by_action()[0].features)

            with path.open("r", newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                columns = reader.fieldnames
            rows[0]["move"] = "7"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(TrainingDataError, "Unsupported action pair"):
                read_examples(path)

    def test_reader_rejects_a_row_that_no_longer_matches_its_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sessions = root / "sessions"
            sessions.mkdir()
            self.write_session_rows(
                sessions,
                "history_one.csv",
                "F",
                [examples_by_action()[0].features],
            )
            combined = root / "history_all.csv"
            combine(sessions, combined)

            with combined.open("r", newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                columns = reader.fieldnames
                rows = list(reader)
            rows[0]["ir0"] = "76"
            with combined.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)

            with self.assertRaisesRegex(TrainingDataError, "row_hash does not match"):
                read_examples(combined)

    def test_reader_rejects_a_session_hash_that_no_longer_matches_its_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sessions = root / "sessions"
            sessions.mkdir()
            self.write_session_rows(
                sessions,
                "history_one.csv",
                "F",
                [examples_by_action()[0].features],
            )
            combined = root / "history_all.csv"
            combine(sessions, combined)

            with combined.open("r", newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                columns = reader.fieldnames
                rows = list(reader)
            rows[0]["session_hash"] = "0" * 64
            with combined.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)

            with self.assertRaisesRegex(TrainingDataError, "session_hash does not match"):
                read_examples(combined)

    def test_assignment_smell_bins_match_history_and_live_observations(self):
        with tempfile.TemporaryDirectory() as temp:
            features = ("L",) * 8 + ("R",)
            path = self.write_session(Path(temp), "right.csv", "R", features)
            raw = [75] * 8 + [30]
            self.assertEqual(read_examples(path)[0].features, features)
            self.assertEqual(encode_sensors(raw), features)
            self.assertEqual(read_examples(path)[0].features[-1], "R")
            self.assertEqual(encode_sensors(raw)[-1], "R")

    def test_session_merge_and_heldout_metrics(self):
        rows = examples_by_action()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sessions = root / "sessions"
            sessions.mkdir()
            train_dir = sessions / "train"
            test_dir = sessions / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            for action, row in zip(ACTIONS, rows):
                self.write_session(train_dir, f"history_train_{action}.csv", action, row.features)
                test_features = list(row.features)
                test_features[0] = {"C": "N", "N": "C", "F": "M", "L": "M"}[test_features[0]]
                self.write_session(test_dir, f"history_test_{action}.csv", action, tuple(test_features))

            train_path = root / "train.csv"
            test_path = root / "test.csv"
            self.assertEqual(combine(train_dir, train_path), 4)
            self.assertEqual(combine(test_dir, test_path), 4)
            combined_path = root / "all_sessions.csv"
            self.assertEqual(combine([train_dir, test_dir], combined_path), 8)
            with train_path.open(newline="", encoding="utf-8") as stream:
                merged_rows = list(csv.DictReader(stream))
            self.assertEqual(
                {row["collection_mode"] for row in merged_rows}, {"unspecified"}
            )
            report = evaluate(train_path, test_path)
            self.assertEqual(report["train_sessions"], 4)
            self.assertEqual(report["test_sessions"], 4)
            self.assertEqual(report["accuracy"], 1.0)
            self.assertEqual(report["macro_f1"], 1.0)
            self.assertEqual(report["majority_baseline"]["action"], "F")
            self.assertEqual(report["majority_baseline"]["accuracy"], 0.25)
            self.assertEqual(report["majority_baseline"]["balanced_accuracy"], 0.25)
            self.assertAlmostEqual(report["majority_baseline"]["macro_f1"], 0.1)

            for path in test_dir.glob("history_*.csv"):
                path.unlink()
            self.write_session(test_dir, "history_renamed_copy.csv", "F", rows[0].features)
            combine(test_dir, test_path)
            with self.assertRaisesRegex(TrainingDataError, "duplicate recordings"):
                evaluate(train_path, test_path)

    def test_session_merge_accepts_an_explicit_history_file(self):
        example = examples_by_action()[0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.write_session(root, "history_assignment4.csv", "F", example.features)
            output = root / "history_all.csv"
            self.assertEqual(combine([], output, input_files=[source]), 1)
            merged = read_examples(output)
            self.assertEqual(merged[0].action, "F")
            with output.open(newline="", encoding="utf-8") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["source_file"], "history_assignment4.csv")

    def test_grouped_evaluation_holds_out_complete_sessions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sessions = root / "sessions"
            sessions.mkdir()
            bins = ("C", "N", "M", "F", "L")
            reverse_bins = {"C": 0, "N": 10, "M": 25, "F": 50, "L": 75}
            smell_values = {"C": 0, "L": -30, "R": 30, "A": -60, "Z": 60, "B": 120}
            for session_index in range(5):
                path = sessions / f"history_demo_{session_index}.csv"
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=BASE_COLUMNS)
                    writer.writeheader()
                    for example in examples_by_action():
                        features = list(example.features)
                        features[0] = bins[session_index]
                        row = {f"ir{i}": reverse_bins[features[i]] for i in range(8)}
                        row.update(
                            angle=smell_values[features[8]],
                            turn=ACTION_COMMANDS[example.action][0],
                            move=ACTION_COMMANDS[example.action][1],
                        )
                        writer.writerow(row)
            merged = root / "all_sessions.csv"
            self.assertEqual(combine(sessions, merged), 20)
            report = evaluate_grouped(merged)
            self.assertEqual(report["evaluation"], "leave_one_session_out")
            self.assertEqual(report["sessions"], 5)
            self.assertEqual(report["rows"], 20)
            self.assertEqual(len(report["folds"]), 5)
            self.assertTrue(all(fold["train_rows"] == 16 for fold in report["folds"]))
            self.assertEqual(
                sum(sum(row.values()) for row in report["pooled"]["confusion_matrix"].values()),
                20,
            )

    def test_session_merge_rejects_duplicate_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = self.write_session(root, "history_first.csv", "F", examples_by_action()[0].features)
            second = root / "history_copy.csv"
            second.write_bytes(first.read_bytes())
            with self.assertRaisesRegex(TrainingDataError, "duplicates the recording"):
                combine(root, root / "merged.csv")

    def test_evaluator_requires_recording_hashes(self):
        rows = examples_by_action()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir = root / "train"
            test_dir = root / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            for action, row in zip(ACTIONS, rows):
                self.write_session(train_dir, f"history_train_{action}.csv", action, row.features)
                test_features = list(row.features)
                test_features[0] = {"C": "N", "N": "C", "F": "M", "L": "M"}[test_features[0]]
                self.write_session(test_dir, f"history_test_{action}.csv", action, tuple(test_features))

            train_path = root / "train.csv"
            test_path = root / "test.csv"
            combine(train_dir, train_path)
            combine(test_dir, test_path)

            with test_path.open("r", newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                columns = [column for column in reader.fieldnames if column != "session_hash"]
                test_rows = list(reader)
            with test_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows({column: row[column] for column in columns} for row in test_rows)

            with self.assertRaisesRegex(TrainingDataError, "requires session_hash on every row"):
                evaluate(train_path, test_path)

    def test_evaluator_rejects_inconsistent_hashes_within_session(self):
        rows = examples_by_action()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir = root / "train"
            test_dir = root / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            for action, row in zip(ACTIONS, rows):
                self.write_session(train_dir, f"history_train_{action}.csv", action, row.features)
                test_features = list(row.features)
                test_features[0] = {"C": "N", "N": "C", "F": "M", "L": "M"}[test_features[0]]
                holdout_rows = [tuple(test_features)]
                if action == "F":
                    holdout_rows.append(tuple(test_features))
                self.write_session_rows(
                    test_dir,
                    f"history_test_{action}.csv",
                    action,
                    holdout_rows,
                )

            train_path = root / "train.csv"
            test_path = root / "test.csv"
            combine(train_dir, train_path)
            combine(test_dir, test_path)

            with test_path.open("r", newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                columns = reader.fieldnames
                test_rows = list(reader)
            repeated_session = next(
                session_id
                for session_id in {row["session_id"] for row in test_rows}
                if sum(row["session_id"] == session_id for row in test_rows) > 1
            )
            next(row for row in test_rows if row["session_id"] == repeated_session)[
                "session_hash"
            ] = "edited-metadata"
            with test_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(test_rows)

            with self.assertRaisesRegex(TrainingDataError, "inconsistent session_hash"):
                evaluate(train_path, test_path)

    def test_evaluator_rejects_shared_recording_segment(self):
        rows = examples_by_action()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir = root / "train"
            test_dir = root / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            shared = rows[0].features
            train_prefix = tuple(["C"] + list(shared[1:]))
            test_prefix = tuple(["N"] + list(shared[1:]))
            shared_sequence = [
                tuple([first_bin] + list(shared[1:]))
                for first_bin in ("C", "N", "M", "F", "L", "C", "N", "M")
            ]

            self.write_session_rows(
                train_dir,
                "history_train_F.csv",
                "F",
                [train_prefix] + shared_sequence,
            )
            self.write_session_rows(
                test_dir,
                "history_test_F.csv",
                "F",
                [test_prefix] + shared_sequence,
            )
            for action, row in zip(ACTIONS[1:], rows[1:]):
                self.write_session(train_dir, f"history_train_{action}.csv", action, row.features)
                test_features = list(row.features)
                test_features[0] = {"C": "N", "N": "C", "F": "M", "L": "M"}[test_features[0]]
                self.write_session(test_dir, f"history_test_{action}.csv", action, tuple(test_features))

            train_path = root / "train.csv"
            test_path = root / "test.csv"
            combine(train_dir, train_path)
            combine(test_dir, test_path)
            with self.assertRaisesRegex(TrainingDataError, "exact sequence of 8 sensor/action rows"):
                evaluate(train_path, test_path)

    def test_evaluator_rejects_long_repeated_two_state_segment(self):
        rows = examples_by_action()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, test_dir = root / "train", root / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            shared = [tuple(["C" if i % 2 == 0 else "N"] + list(rows[0].features[1:]))
                      for i in range(30)]
            self.write_session_rows(train_dir, "history_train_F.csv", "F",
                                    [("M",) + rows[0].features[1:], *shared])
            self.write_session_rows(test_dir, "history_test_F.csv", "F",
                                    [("F",) + rows[0].features[1:], *shared])
            for action, row in zip(ACTIONS[1:], rows[1:]):
                self.write_session(train_dir, f"history_train_{action}.csv", action, row.features)
                changed = ("M",) + row.features[1:]
                self.write_session(test_dir, f"history_test_{action}.csv", action, changed)
            train_path, test_path = root / "train.csv", root / "test.csv"
            combine(train_dir, train_path)
            combine(test_dir, test_path)
            with self.assertRaisesRegex(TrainingDataError, "exact sequence of 30 sensor/action rows"):
                evaluate(train_path, test_path)


if __name__ == "__main__":
    unittest.main()
