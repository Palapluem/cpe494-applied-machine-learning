import unittest

from evaluate_live import bootstrap_mean_ci, summarize_results


def scene_result(dataset, *, foods, collisions, distance, seed=7):
    return {
        "dataset": dataset,
        "seed": seed,
        "start": [20, 560],
        "random_food": False,
        "start_heading_degrees": 0,
        "actions": 1000,
        "foods": foods,
        "collisions": collisions,
        "longest_collision_action_streak": collisions,
        "food_actions": [900] if foods else [],
        "first_pose_cycle": None,
        "stationary_tail_actions": 0,
        "distance_traveled": distance,
        "confined_windows": 0,
    }


class EvaluationSummaryTests(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_handles_single_scene(self):
        values = [1.0, 2.0, 4.0, 8.0]
        self.assertEqual(bootstrap_mean_ci(values), bootstrap_mean_ci(values))
        self.assertEqual(bootstrap_mean_ci([3.5]), [3.5, 3.5])

    def test_paired_summary_reports_deltas_and_guardrail_counts(self):
        rows = [
            scene_result("baseline", foods=1, collisions=3, distance=25),
            scene_result("baseline", foods=0, collisions=1, distance=10, seed=8),
            scene_result("candidate", foods=3, collisions=2, distance=40),
            scene_result("candidate", foods=1, collisions=0, distance=20, seed=8),
        ]
        summary = summarize_results(rows)
        baseline = summary["by_dataset"]["baseline"]
        candidate = summary["by_dataset"]["candidate"]
        self.assertEqual(baseline["foods_total"], 1)
        self.assertEqual(candidate["foods_total"], 4)
        self.assertEqual(candidate["scenes_with_food_after_halfway"], 2)
        food_delta = summary["paired_comparisons"][0]["candidate_minus_baseline"]["foods"]
        self.assertEqual(food_delta["mean"], 1.5)
        self.assertEqual(len(food_delta["bootstrap_95pct_ci"]), 2)

    def test_paired_summary_rejects_different_scene_sets(self):
        rows = [
            scene_result("baseline", foods=0, collisions=0, distance=0),
            scene_result("candidate", foods=0, collisions=0, distance=0, seed=8),
        ]
        with self.assertRaisesRegex(ValueError, "same scene keys"):
            summarize_results(rows)


if __name__ == "__main__":
    unittest.main()
