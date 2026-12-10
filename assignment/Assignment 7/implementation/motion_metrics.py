"""Evaluation-only motion metrics for one simulator episode.

Record each executed action with the distance to its current food *before*
the action and whether the action ate that food. This module only observes
the values supplied by the evaluator; it does not choose or change actions.
"""

NEAR_FOOD_DISTANCE = 50.0
_ACTIONS = ("F", "B", "L", "R")
_TURNS = ("L", "R")
_HALF_TURN_ACTIONS = 36  # The starter turns five degrees per command.


class EpisodeMotionMetrics:
    """Accumulate motion metrics for a single episode.

    A food attempt starts at the beginning of the episode or immediately
    after the previous food was eaten. Near-food turns in that attempt are
    added to ``near_food_turns_successful`` only when the food is eaten.
    Unfinished attempts are therefore excluded from that count automatically.

    Food is assumed to change only after it is eaten. Create a new instance
    for each episode.
    """

    def __init__(self) -> None:
        self._actions = 0
        self._turns = 0
        self._previous_turn = None
        self._turn_streak = 0
        self._half_turn_streaks = 0
        self._full_turn_streaks = 0
        self._foods_eaten = 0
        self._pending_near_food_turns = 0
        self._pending_half_turn = False
        self._successful_approaches_with_half_turn = 0
        self._near_food_turns_successful = 0
        self._near_food_turn_streak = 0
        self._max_consecutive_near_food_turns = 0
        self._previous_near_turn = None
        self._same_direction_streak = 0
        self._near_food_half_turn_streaks = 0
        self._near_food_turn_reversals = 0

    def record_step(
        self,
        action: str,
        distance_to_food: float,
        *,
        food_eaten: bool = False,
    ) -> None:
        """Record one executed action and the resulting food event.

        ``distance_to_food`` is the nonnegative center-to-center distance
        measured before executing the action, using the food that was the
        target at that time. Exactly 50 units is not near food. ``food_eaten``
        indicates whether that action ate the target; it is not a food count.
        """
        if action not in _ACTIONS:
            raise ValueError("action must be one of F, B, L, or R")
        is_turn = action in _TURNS
        near_food_turn = is_turn and distance_to_food < NEAR_FOOD_DISTANCE

        self._actions += 1
        if is_turn:
            self._turns += 1
            self._turn_streak = self._turn_streak + 1 if action == self._previous_turn else 1
            self._previous_turn = action
            if self._turn_streak == _HALF_TURN_ACTIONS:
                self._half_turn_streaks += 1
            elif self._turn_streak == 2 * _HALF_TURN_ACTIONS:
                self._full_turn_streaks += 1
        else:
            self._turn_streak = 0
            self._previous_turn = None

        if near_food_turn:
            self._pending_near_food_turns += 1
            self._near_food_turn_streak += 1
            self._max_consecutive_near_food_turns = max(
                self._max_consecutive_near_food_turns, self._near_food_turn_streak
            )
            if action == self._previous_near_turn:
                self._same_direction_streak += 1
            else:
                if self._previous_near_turn is not None:
                    self._near_food_turn_reversals += 1
                self._same_direction_streak = 1
            self._previous_near_turn = action
            if self._same_direction_streak == _HALF_TURN_ACTIONS:
                self._near_food_half_turn_streaks += 1
                self._pending_half_turn = True
        else:
            self._near_food_turn_streak = 0
            self._same_direction_streak = 0
            self._previous_near_turn = None

        if food_eaten:
            self._foods_eaten += 1
            self._near_food_turns_successful += self._pending_near_food_turns
            self._successful_approaches_with_half_turn += int(self._pending_half_turn)
            self._pending_near_food_turns = 0
            self._pending_half_turn = False

    def summary(self) -> dict[str, int]:
        """Return a snapshot; unfinished food attempts remain uncommitted."""
        return {
            "actions": self._actions,
            "turns": self._turns,
            "half_turn_streaks": self._half_turn_streaks,
            "full_turn_streaks": self._full_turn_streaks,
            "foods_eaten": self._foods_eaten,
            "near_food_turns_successful": self._near_food_turns_successful,
            "near_food_turns_unfinished": self._pending_near_food_turns,
            "max_consecutive_near_food_turns": self._max_consecutive_near_food_turns,
            "near_food_half_turn_streaks": self._near_food_half_turn_streaks,
            "successful_approaches_with_half_turn": self._successful_approaches_with_half_turn,
            "near_food_turn_reversals": self._near_food_turn_reversals,
        }
