from __future__ import annotations

from dataclasses import dataclass

import numpy as np


CATEGORY_NAMES = [
    "ones",
    "twos",
    "threes",
    "fours",
    "fives",
    "sixes",
    "three_of_a_kind",
    "four_of_a_kind",
    "full_house",
    "small_straight",
    "large_straight",
    "yacht",
    "chance",
]

NUM_DICE = 5
NUM_CATEGORIES = len(CATEGORY_NAMES)
ROLL_ACTIONS = 32  # 5-bit keep mask
UPPER_BONUS_THRESHOLD = 63
UPPER_BONUS_REWARD = 35


@dataclass
class ScoreResult:
    category_scores: np.ndarray
    upper_sum: int
    bonus: int
    total: int


def compute_totals(scorecard: np.ndarray) -> ScoreResult:
    used = scorecard >= 0
    upper_sum = int(np.sum(scorecard[:6][scorecard[:6] >= 0]))
    bonus = UPPER_BONUS_REWARD if upper_sum >= UPPER_BONUS_THRESHOLD else 0
    total = int(np.sum(scorecard[used]) + bonus) if np.any(used) else bonus
    return ScoreResult(category_scores=scorecard.copy(), upper_sum=upper_sum, bonus=bonus, total=total)
