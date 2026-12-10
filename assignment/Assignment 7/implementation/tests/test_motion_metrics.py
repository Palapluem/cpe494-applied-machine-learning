import unittest

from motion_metrics import EpisodeMotionMetrics


class EpisodeMotionMetricsTests(unittest.TestCase):
    def test_recorded_seed_11_turns_before_third_food(self):
        metrics = EpisodeMotionMetrics()
        # Recorded actions 776-827: 52 right turns at distance 38.03.
        for _ in range(52):
            metrics.record_step("R", 38.03)
        self.assertEqual(metrics.summary()["near_food_turns_successful"], 0)
        self.assertEqual(metrics.summary()["near_food_turns_unfinished"], 52)
        self.assertEqual(metrics.summary()["max_consecutive_near_food_turns"], 52)
        self.assertEqual(metrics.summary()["successful_approaches_with_half_turn"], 0)

        # Recorded actions 828-832: F F F R F (eat).
        for action, distance, ate in (
            ("F", 38.03, False), ("F", 33.06, False),
            ("F", 28.11, False), ("R", 23.17, False),
            ("F", 23.17, True),
        ):
            metrics.record_step(action, distance, food_eaten=ate)
        self.assertEqual(metrics.summary(), {
            "actions": 57,
            "turns": 53,
            "half_turn_streaks": 1,
            "full_turn_streaks": 0,
            "foods_eaten": 1,
            "near_food_turns_successful": 53,
            "near_food_turns_unfinished": 0,
            "max_consecutive_near_food_turns": 52,
            "near_food_half_turn_streaks": 1,
            "successful_approaches_with_half_turn": 1,
            "near_food_turn_reversals": 0,
        })

    def test_unfinished_pursuit_counts_for_maximum_but_not_successes(self):
        metrics = EpisodeMotionMetrics()
        for action, distance, ate in (
            ("R", 25.0, False), ("L", 25.0, False),
            ("F", 20.0, True),
            ("R", 30.0, False), ("L", 20.0, False), ("R", 10.0, False),
        ):
            metrics.record_step(action, distance, food_eaten=ate)
        self.assertEqual(metrics.summary(), {
            "actions": 6,
            "turns": 5,
            "half_turn_streaks": 0,
            "full_turn_streaks": 0,
            "foods_eaten": 1,
            "near_food_turns_successful": 2,
            "near_food_turns_unfinished": 3,
            "max_consecutive_near_food_turns": 3,
            "near_food_half_turn_streaks": 0,
            "successful_approaches_with_half_turn": 0,
            "near_food_turn_reversals": 3,
        })

    def test_near_food_boundary_is_strictly_less_than_50(self):
        metrics = EpisodeMotionMetrics()
        for action, distance, ate in (
            ("L", 49.999, False), ("R", 50.0, False),
            ("L", 50.001, False), ("R", 0.0, False),
            ("B", 0.0, True),
        ):
            metrics.record_step(action, distance, food_eaten=ate)
        self.assertEqual(metrics.summary(), {
            "actions": 5,
            "turns": 4,
            "half_turn_streaks": 0,
            "full_turn_streaks": 0,
            "foods_eaten": 1,
            "near_food_turns_successful": 2,
            "near_food_turns_unfinished": 0,
            "max_consecutive_near_food_turns": 1,
            "near_food_half_turn_streaks": 0,
            "successful_approaches_with_half_turn": 0,
            "near_food_turn_reversals": 0,
        })

    def test_multiple_foods_and_independent_episode(self):
        metrics = EpisodeMotionMetrics()
        for action, distance, ate in (
            ("R", 49.0, False), ("F", 40.0, True),
            ("B", 100.0, False), ("L", 30.0, False),
            ("F", 25.0, True), ("R", 10.0, False),
        ):
            metrics.record_step(action, distance, food_eaten=ate)
        self.assertEqual(metrics.summary(), {
            "actions": 6,
            "turns": 3,
            "half_turn_streaks": 0,
            "full_turn_streaks": 0,
            "foods_eaten": 2,
            "near_food_turns_successful": 2,
            "near_food_turns_unfinished": 1,
            "max_consecutive_near_food_turns": 1,
            "near_food_half_turn_streaks": 0,
            "successful_approaches_with_half_turn": 0,
            "near_food_turn_reversals": 0,
        })
        self.assertEqual(EpisodeMotionMetrics().summary()["actions"], 0)

    def test_counts_spins_away_from_food_and_resets_on_direction_change(self):
        metrics = EpisodeMotionMetrics()
        for action in "R" * 144 + "L" * 35 + "F" + "L" * 36:
            metrics.record_step(action, 150.0)
        result = metrics.summary()
        self.assertEqual(result["half_turn_streaks"], 2)
        self.assertEqual(result["full_turn_streaks"], 1)
        self.assertEqual(result["near_food_half_turn_streaks"], 0)

    def test_unknown_action_is_rejected(self):
        metrics = EpisodeMotionMetrics()
        with self.assertRaises(ValueError):
            metrics.record_step("W", 10.0)
        self.assertEqual(metrics.summary()["actions"], 0)


if __name__ == "__main__":
    unittest.main()
