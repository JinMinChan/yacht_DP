from __future__ import annotations

import math
import time
from functools import lru_cache
from itertools import product
from typing import Dict, List, Tuple

import numpy as np

from core.yacht_core import NUM_CATEGORIES, NUM_DICE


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

CATEGORY_LABELS_KO = [
    "에이스",
    "듀얼",
    "트리플",
    "쿼드",
    "펜타",
    "헥사",
    "쓰리 오브 어 카인드",
    "포 오브 어 카인드",
    "풀하우스",
    "스몰 스트레이트",
    "라지 스트레이트",
    "요트",
    "찬스",
]

Counts = Tuple[int, int, int, int, int, int]  # faces 1..6
Action = Tuple[str, object]

UPPER_BONUS_THRESHOLD = 63
UPPER_BONUS_REWARD = 35


def counts_from_dice_values(dice_values: List[int]) -> Counts:
    cnt = [0] * 6
    for d in dice_values:
        x = int(d)
        if 1 <= x <= 6:
            cnt[x - 1] += 1
    return tuple(cnt)  # type: ignore[return-value]


@lru_cache(maxsize=None)
def available_categories(mask: int) -> Tuple[int, ...]:
    return tuple(i for i in range(NUM_CATEGORIES) if (mask >> i) & 1)


@lru_cache(maxsize=None)
def score_category_from_counts(category_idx: int, counts: Counts) -> int:
    total = int(sum((i + 1) * counts[i] for i in range(6)))
    if category_idx < 6:
        face = category_idx + 1
        return face * counts[face - 1]
    if category_idx == 6:
        return total if max(counts) >= 3 else 0
    if category_idx == 7:
        return total if max(counts) >= 4 else 0
    if category_idx == 8:
        nz = sorted(x for x in counts if x > 0)
        return 25 if nz == [2, 3] else 0
    if category_idx == 9:
        faces = {i + 1 for i, x in enumerate(counts) if x > 0}
        return 30 if any(s.issubset(faces) for s in ({1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6})) else 0
    if category_idx == 10:
        faces = {i + 1 for i, x in enumerate(counts) if x > 0}
        return 40 if faces in ({1, 2, 3, 4, 5}, {2, 3, 4, 5, 6}) else 0
    if category_idx == 11:
        return 50 if max(counts) == 5 else 0
    if category_idx == 12:
        return total
    raise ValueError(f"invalid category index: {category_idx}")


@lru_cache(maxsize=None)
def roll_outcomes(n_dice: int) -> Tuple[Tuple[Counts, float], ...]:
    if n_dice < 0 or n_dice > 5:
        raise ValueError("n_dice must be in [0,5]")
    if n_dice == 0:
        return (((0, 0, 0, 0, 0, 0), 1.0),)

    acc: Dict[Counts, int] = {}
    for faces in product((1, 2, 3, 4, 5, 6), repeat=n_dice):
        cnt = [0] * 6
        for f in faces:
            cnt[f - 1] += 1
        key: Counts = tuple(cnt)  # type: ignore[assignment]
        acc[key] = acc.get(key, 0) + 1
    total = float(6**n_dice)
    return tuple((k, v / total) for k, v in acc.items())


@lru_cache(maxsize=None)
def keep_options(counts: Counts) -> Tuple[Counts, ...]:
    options: List[Counts] = []

    def rec(i: int, cur: List[int]) -> None:
        if i == 6:
            # keep-all is dominated: same state and no reroll benefit
            if sum(cur) < NUM_DICE:
                options.append(tuple(cur))  # type: ignore[arg-type]
            return
        for k in range(counts[i] + 1):
            cur.append(k)
            rec(i + 1, cur)
            cur.pop()

    rec(0, [])
    return tuple(options)


@lru_cache(maxsize=None)
def transition_from_keep(keep: Counts) -> Tuple[Tuple[Counts, float], ...]:
    reroll_n = NUM_DICE - sum(keep)
    out: List[Tuple[Counts, float]] = []
    for add, p in roll_outcomes(reroll_n):
        nxt = tuple(keep[i] + add[i] for i in range(6))  # type: ignore[assignment]
        out.append((nxt, p))
    return tuple(out)


def scorecard_to_mask_and_upper(scorecard: np.ndarray) -> Tuple[int, int]:
    mask = 0
    upper_sum = 0
    for i in range(NUM_CATEGORIES):
        v = int(scorecard[i])
        if v < 0:
            mask |= 1 << i
        elif i < 6:
            upper_sum += v
    return mask, min(upper_sum, UPPER_BONUS_THRESHOLD)


class YachtDPPolicy:
    """
    Fast DP-based policy:
    - Exact DP inside a turn (keep/reroll tree).
    - Future-turn value is approximated by category opportunity cost.
    """

    def __init__(self, bonus_temperature: float = 6.0, verbose: bool = False) -> None:
        self.bonus_temperature = float(bonus_temperature)
        self.verbose = bool(verbose)

        self._category_roll_cache: Dict[Tuple[int, Counts, int], float] = {}
        self._leaf_cache: Dict[Tuple[int, int], float] = {}
        self._roll_cache: Dict[Tuple[int, int, Counts, int], float] = {}

        self._category_start_ev = self._build_category_start_ev()

    def _build_category_start_ev(self) -> List[float]:
        out: List[float] = []
        for cidx in range(NUM_CATEGORIES):
            ev = 0.0
            for counts, p in roll_outcomes(NUM_DICE):
                ev += p * self._category_value(cidx, counts, 2)
            out.append(float(ev))
        return out

    def _category_value(self, category_idx: int, counts: Counts, rerolls_left: int) -> float:
        key = (category_idx, counts, rerolls_left)
        if key in self._category_roll_cache:
            return self._category_roll_cache[key]

        best = float(score_category_from_counts(category_idx, counts))
        if rerolls_left > 0:
            for keep in keep_options(counts):
                ev = 0.0
                for nxt, p in transition_from_keep(keep):
                    ev += p * self._category_value(category_idx, nxt, rerolls_left - 1)
                if ev > best:
                    best = ev
        self._category_roll_cache[key] = best
        return best

    def _expected_bonus(self, mask: int, upper_sum: int) -> float:
        if upper_sum >= UPPER_BONUS_THRESHOLD:
            return float(UPPER_BONUS_REWARD)

        open_upper = [i for i in range(6) if (mask >> i) & 1]
        if not open_upper:
            return 0.0

        max_upper = upper_sum + sum((i + 1) * NUM_DICE for i in open_upper)
        if max_upper < UPPER_BONUS_THRESHOLD:
            return 0.0

        expected_upper = upper_sum + sum(self._category_start_ev[i] for i in open_upper)
        margin = expected_upper - UPPER_BONUS_THRESHOLD
        prob = 1.0 / (1.0 + math.exp(-margin / self.bonus_temperature))
        return float(UPPER_BONUS_REWARD * prob)

    def _leaf_game_value(self, mask: int, upper_sum: int) -> float:
        key = (mask, upper_sum)
        if key in self._leaf_cache:
            return self._leaf_cache[key]
        if mask == 0:
            val = float(UPPER_BONUS_REWARD if upper_sum >= UPPER_BONUS_THRESHOLD else 0)
            self._leaf_cache[key] = val
            return val

        remaining = sum(self._category_start_ev[c] for c in available_categories(mask))
        bonus_ev = self._expected_bonus(mask, upper_sum)
        val = float(remaining + bonus_ev)
        self._leaf_cache[key] = val
        return val

    def _roll_value(self, mask: int, upper_sum: int, counts: Counts, rerolls_left: int) -> float:
        key = (mask, upper_sum, counts, rerolls_left)
        if key in self._roll_cache:
            return self._roll_cache[key]

        best = -1e18

        for cidx in available_categories(mask):
            sc = score_category_from_counts(cidx, counts)
            next_mask = mask & ~(1 << cidx)
            next_upper = upper_sum
            if cidx < 6:
                next_upper = min(UPPER_BONUS_THRESHOLD, upper_sum + sc)
            v = float(sc) + self._leaf_game_value(next_mask, next_upper)
            if v > best:
                best = v

        if rerolls_left > 0:
            for keep in keep_options(counts):
                ev = 0.0
                for nxt, p in transition_from_keep(keep):
                    ev += p * self._roll_value(mask, upper_sum, nxt, rerolls_left - 1)
                if ev > best:
                    best = ev

        self._roll_cache[key] = best
        return best

    def _best_action(self, mask: int, upper_sum: int, counts: Counts, rerolls_left: int) -> Tuple[Action, float]:
        best_action: Action = ("score", 12)
        best_value = -1e18

        for cidx in available_categories(mask):
            sc = score_category_from_counts(cidx, counts)
            next_mask = mask & ~(1 << cidx)
            next_upper = upper_sum
            if cidx < 6:
                next_upper = min(UPPER_BONUS_THRESHOLD, upper_sum + sc)
            v = float(sc) + self._leaf_game_value(next_mask, next_upper)
            if v > best_value:
                best_value = v
                best_action = ("score", cidx)

        if rerolls_left > 0:
            for keep in keep_options(counts):
                ev = 0.0
                for nxt, p in transition_from_keep(keep):
                    ev += p * self._roll_value(mask, upper_sum, nxt, rerolls_left - 1)
                if ev > best_value:
                    best_value = ev
                    best_action = ("reroll", keep)

        return best_action, best_value

    @staticmethod
    def _indices_for_keep_counts(dice: List[int], keep: Counts) -> List[int]:
        need = list(keep)
        kept: List[int] = []
        for i, v in enumerate(dice, start=1):
            face = int(v) - 1
            if 0 <= face < 6 and need[face] > 0:
                kept.append(i)
                need[face] -= 1
        return kept

    def recommend(
        self,
        scorecard: np.ndarray,
        dice_values: List[int],
        rerolls_left: int,
        first_roll_required: bool,
    ) -> Dict[str, object]:
        if first_roll_required:
            return {
                "action_type": "roll",
                "first_roll_required": True,
                "keep_indices": [],
                "reroll_indices": [1, 2, 3, 4, 5],
                "human_hint": "첫 굴리기 단계: 굴리기 버튼을 누르세요.",
            }

        mask, upper_sum = scorecard_to_mask_and_upper(scorecard)
        counts = counts_from_dice_values(dice_values)

        start = time.perf_counter()
        action, ev = self._best_action(mask, upper_sum, counts, int(rerolls_left))
        elapsed = time.perf_counter() - start

        if action[0] == "score":
            cidx = int(action[1])  # type: ignore[index]
            sc = score_category_from_counts(cidx, counts)
            return {
                "action_type": "select",
                "category_index": cidx,
                "category_key": CATEGORY_NAMES[cidx],
                "category_ko": CATEGORY_LABELS_KO[cidx],
                "predicted_score_now": int(sc),
                "expected_value": float(ev),
                "timed_out": False,
                "elapsed_sec": float(elapsed),
                "human_hint": f"{CATEGORY_LABELS_KO[cidx]} 칸에 기록하세요. (즉시 {sc}점)",
            }

        keep = action[1]  # type: ignore[index]
        assert isinstance(keep, tuple)
        keep_indices = self._indices_for_keep_counts(dice_values, keep)
        reroll_indices = [i for i in range(1, NUM_DICE + 1) if i not in keep_indices]
        keep_values = [int(dice_values[i - 1]) for i in keep_indices]
        reroll_values = [int(dice_values[i - 1]) for i in reroll_indices]

        if keep_values:
            uniq = sorted(set(keep_values))
            if len(uniq) == 1:
                hint = f"{uniq[0]} 눈 {len(keep_values)}개를 유지하고 나머지를 다시 굴리세요."
            else:
                hint = "선택한 주사위를 유지하고 나머지를 다시 굴리세요."
        else:
            hint = "모든 주사위를 다시 굴리세요."

        keep_mask = 0
        for idx in keep_indices:
            keep_mask |= 1 << (idx - 1)

        return {
            "action_type": "roll",
            "first_roll_required": False,
            "keep_indices": keep_indices,
            "reroll_indices": reroll_indices,
            "keep_values": keep_values,
            "reroll_values": reroll_values,
            "keep_mask": int(keep_mask),
            "expected_value": float(ev),
            "timed_out": False,
            "elapsed_sec": float(elapsed),
            "human_hint": hint,
        }

    def cache_stats(self) -> Dict[str, int]:
        return {
            "category_roll_cache": len(self._category_roll_cache),
            "leaf_cache": len(self._leaf_cache),
            "roll_cache": len(self._roll_cache),
        }

    def baseline_values(self) -> Dict[str, float]:
        return {CATEGORY_NAMES[i]: float(v) for i, v in enumerate(self._category_start_ev)}
