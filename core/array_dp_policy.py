from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from numba import njit  # type: ignore

    _NUMBA_AVAILABLE = True
except Exception:
    njit = None  # type: ignore[assignment]
    _NUMBA_AVAILABLE = False

from core.dp_optimal_policy import (
    CATEGORY_LABELS_KO,
    CATEGORY_NAMES,
    NUM_DICE,
    UPPER_BONUS_REWARD,
    UPPER_BONUS_THRESHOLD,
    available_categories,
    counts_from_dice_values,
    keep_options,
    roll_outcomes,
    score_category_from_counts,
    scorecard_to_mask_and_upper,
    transition_from_keep,
)


Counts = Tuple[int, int, int, int, int, int]
Action = Tuple[str, object]


class CacheMissError(RuntimeError):
    pass


@dataclass
class ArrayDPStats:
    max_ready_open_categories: int
    future_states_computed: int
    count_states: int
    keep_patterns: int
    keep_out_terms: int
    count_keep_terms: int


@dataclass
class ArrayDPProfile:
    enabled: bool = False
    table_build_sec: float = 0.0
    total_compute_sec: float = 0.0
    v0_sec: float = 0.0
    v1_sec: float = 0.0
    v2_sec: float = 0.0
    f_agg_sec: float = 0.0
    lookup_overhead_sec: float = 0.0
    states_evaluated: int = 0
    count_visits_reroll_layers: int = 0
    keep_visits_total: int = 0
    inner_eval_total: int = 0

    def reset_runtime(self) -> None:
        self.total_compute_sec = 0.0
        self.v0_sec = 0.0
        self.v1_sec = 0.0
        self.v2_sec = 0.0
        self.f_agg_sec = 0.0
        self.lookup_overhead_sec = 0.0
        self.states_evaluated = 0
        self.count_visits_reroll_layers = 0
        self.keep_visits_total = 0
        self.inner_eval_total = 0


@dataclass
class ArrayLazyCacheStats:
    future_requests: int
    future_hits: int
    future_misses: int
    roll_requests: int
    roll_hits: int
    roll_misses: int
    future_cached_states: int
    roll_cached_states: int

    @property
    def future_hit_rate(self) -> float:
        den = int(self.future_requests)
        if den <= 0:
            return 0.0
        return float(self.future_hits) / float(den)

    @property
    def roll_hit_rate(self) -> float:
        den = int(self.roll_requests)
        if den <= 0:
            return 0.0
        return float(self.roll_hits) / float(den)


def _encode6(values: Sequence[int]) -> int:
    # base-6 encoding for 6-face histogram entries
    return (
        int(values[0])
        + (6 * int(values[1]))
        + (36 * int(values[2]))
        + (216 * int(values[3]))
        + (1296 * int(values[4]))
        + (7776 * int(values[5]))
    )


def _decode6(code: int) -> Counts:
    c = int(code)
    out = [0] * 6
    for i in range(6):
        out[i] = c % 6
        c //= 6
    return tuple(out)  # type: ignore[return-value]


def _popcount(x: int) -> int:
    return int(int(x).bit_count())


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _reroll_backup_layer_py(
    n_count: int,
    count_keep_offset: np.ndarray,
    count_keep_id: np.ndarray,
    keep_out_offset: np.ndarray,
    keep_out_count_id: np.ndarray,
    keep_out_prob: np.ndarray,
    base_layer: np.ndarray,
    src_layer: np.ndarray,
    dst_layer: np.ndarray,
) -> None:
    for cid in range(int(n_count)):
        best = float(base_layer[cid])
        p0 = int(count_keep_offset[cid])
        p1 = int(count_keep_offset[cid + 1])
        for p in range(p0, p1):
            keep_id = int(count_keep_id[p])
            q0 = int(keep_out_offset[keep_id])
            q1 = int(keep_out_offset[keep_id + 1])
            ev = 0.0
            for q in range(q0, q1):
                dst = int(keep_out_count_id[q])
                ev += float(keep_out_prob[q]) * float(src_layer[dst])
            if ev > best:
                best = ev
        dst_layer[cid] = best


if _NUMBA_AVAILABLE:
    _reroll_backup_layer_numba = njit(cache=True, fastmath=False, parallel=False)(_reroll_backup_layer_py)
else:
    _reroll_backup_layer_numba = None


class ArrayExactDPSolver:
    """
    Exact DP solver with ndarray + integer indexing.

    - Preserves Bellman equations and strict tie-breaking semantics.
    - Uses local 3-layer reroll DP (V0/V1/V2) and persistent future table F(mask, upper).
    - Uses full upper range (0..63) only in this phase.
    """

    def __init__(
        self,
        max_open_categories: int = 5,
        full_upper_mode: bool = True,
        enable_profiling: bool = False,
        use_numba: Optional[bool] = None,
    ) -> None:
        if not bool(full_upper_mode):
            raise NotImplementedError("only full_upper_mode=True is supported in this phase")

        self.max_open_categories = int(max(0, min(len(CATEGORY_NAMES), int(max_open_categories))))
        self.full_upper_mode = True
        self._profile = ArrayDPProfile(enabled=bool(enable_profiling))
        requested_numba = _env_flag("YACHT_USE_NUMBA", True) if use_numba is None else bool(use_numba)
        self._use_numba = bool(requested_numba and _NUMBA_AVAILABLE and _reroll_backup_layer_numba is not None)
        self._numba_requested = bool(requested_numba)
        self._cache_version = 1

        self._n_masks = 1 << len(CATEGORY_NAMES)
        self._n_upper = int(UPPER_BONUS_THRESHOLD) + 1

        # Persistent future table. NaN means not computed yet.
        self._future = np.full((self._n_masks, self._n_upper), np.nan, dtype=np.float64)
        self._max_ready_k = -1

        # Prepared tables (filled lazily)
        self._prepared = False

        self._outcome_codes_by_n: List[np.ndarray] = []
        self._outcome_probs_by_n: List[np.ndarray] = []

        self._count_hist = np.empty((0, 6), dtype=np.int8)
        self._count_code = np.empty((0,), dtype=np.int32)
        self._count_id_of_code = np.full(6**6, -1, dtype=np.int32)
        self._count_tuple_list: List[Counts] = []
        self._start_count_ids = np.empty((0,), dtype=np.int32)
        self._start_probs = np.empty((0,), dtype=np.float64)

        self._keep_hist = np.empty((0, 6), dtype=np.int8)
        self._keep_sum = np.empty((0,), dtype=np.int8)
        self._keep_id_of_code = np.full(6**6, -1, dtype=np.int32)

        self._keep_out_offset = np.empty((0,), dtype=np.int32)
        self._keep_out_count_id = np.empty((0,), dtype=np.int16)
        self._keep_out_prob = np.empty((0,), dtype=np.float64)

        self._count_keep_offset = np.empty((0,), dtype=np.int32)
        self._count_keep_id = np.empty((0,), dtype=np.int32)

        self._score_cat_count = np.empty((0, 0), dtype=np.int16)
        self._next_mask = np.empty((0, 0), dtype=np.uint16)
        self._next_upper = np.empty((0, 0, 0), dtype=np.uint8)

        self._open_categories_by_mask: List[Tuple[int, ...]] = []
        self._masks_by_popcount: List[np.ndarray] = []
        self._table_hash: Optional[str] = None
        self._count_visits_per_layer = 0
        self._keep_visits_per_layer = 0
        self._inner_eval_per_layer = 0

    @staticmethod
    def _check_deadline(deadline: Optional[float]) -> None:
        if deadline is not None and time.perf_counter() > float(deadline):
            raise TimeoutError("array exact solver timed out")

    @property
    def numba_enabled(self) -> bool:
        return bool(self._use_numba)

    def _prepare_tables(self) -> None:
        if self._prepared:
            return
        t0 = time.perf_counter() if self._profile.enabled else 0.0

        self._build_outcome_tables()
        self._build_count_tables()
        self._build_keep_and_csr_tables()
        self._build_score_and_next_tables()
        self._build_mask_tables()
        self._prepare_future_base()

        if self._profile.enabled:
            self._profile.table_build_sec += float(time.perf_counter() - t0)

        self._prepared = True

    def _build_outcome_tables(self) -> None:
        self._outcome_codes_by_n = []
        self._outcome_probs_by_n = []

        for n in range(NUM_DICE + 1):
            outcomes = roll_outcomes(n)
            codes = np.empty((len(outcomes),), dtype=np.int32)
            probs = np.empty((len(outcomes),), dtype=np.float64)
            for i, (counts, p) in enumerate(outcomes):
                codes[i] = _encode6(counts)
                probs[i] = float(p)
            self._outcome_codes_by_n.append(codes)
            self._outcome_probs_by_n.append(probs)

    def _build_count_tables(self) -> None:
        start_outcomes = roll_outcomes(NUM_DICE)
        n_count = len(start_outcomes)

        expected_count = math.comb(NUM_DICE + 6 - 1, 6 - 1)
        assert n_count == expected_count, f"unexpected count state size: {n_count} != {expected_count}"

        self._count_hist = np.empty((n_count, 6), dtype=np.int8)
        self._count_code = np.empty((n_count,), dtype=np.int32)
        self._count_id_of_code = np.full(6**6, -1, dtype=np.int32)
        self._count_tuple_list = []
        self._start_count_ids = np.arange(n_count, dtype=np.int32)
        self._start_probs = np.empty((n_count,), dtype=np.float64)

        for cid, (counts, p) in enumerate(start_outcomes):
            code = _encode6(counts)
            assert int(self._count_id_of_code[code]) < 0
            self._count_id_of_code[code] = int(cid)
            self._count_code[cid] = int(code)
            self._count_hist[cid, :] = np.asarray(counts, dtype=np.int8)
            self._count_tuple_list.append(counts)
            self._start_probs[cid] = float(p)

        # Ordering must exactly match roll_outcomes(NUM_DICE)
        assert np.array_equal(self._count_code, self._outcome_codes_by_n[NUM_DICE])

    def _build_keep_and_csr_tables(self) -> None:
        n_count = int(self._count_hist.shape[0])

        keep_codes: List[int] = []
        self._keep_id_of_code = np.full(6**6, -1, dtype=np.int32)

        count_keep_offset = np.zeros((n_count + 1,), dtype=np.int32)
        count_keep_ids: List[int] = []

        for cid in range(n_count):
            counts = self._count_tuple_list[cid]
            opts = keep_options(counts)
            for keep in opts:
                kcode = _encode6(keep)
                kid = int(self._keep_id_of_code[kcode])
                if kid < 0:
                    kid = len(keep_codes)
                    self._keep_id_of_code[kcode] = int(kid)
                    keep_codes.append(int(kcode))
                count_keep_ids.append(int(kid))
            count_keep_offset[cid + 1] = int(len(count_keep_ids))

        n_keep = len(keep_codes)
        expected_keep = sum(math.comb(s + 6 - 1, 6 - 1) for s in range(NUM_DICE))
        assert n_keep == expected_keep, f"unexpected keep pattern size: {n_keep} != {expected_keep}"

        keep_hist = np.empty((n_keep, 6), dtype=np.int8)
        keep_sum = np.empty((n_keep,), dtype=np.int8)

        for kid, code in enumerate(keep_codes):
            hist = _decode6(code)
            keep_hist[kid, :] = np.asarray(hist, dtype=np.int8)
            keep_sum[kid] = int(sum(hist))
            # keep-all is excluded by keep_options
            assert int(keep_sum[kid]) < NUM_DICE

        keep_out_offset = np.zeros((n_keep + 1,), dtype=np.int32)
        keep_out_count: List[int] = []
        keep_out_prob: List[float] = []

        for kid in range(n_keep):
            keep_tuple = tuple(int(x) for x in keep_hist[kid, :])
            trans = transition_from_keep(keep_tuple)
            reroll_n = int(NUM_DICE - int(keep_sum[kid]))

            # Must match outcome ordering from roll_outcomes(reroll_n)
            assert len(trans) == int(self._outcome_codes_by_n[reroll_n].shape[0])

            for nxt, p in trans:
                ncode = _encode6(nxt)
                ncount_id = int(self._count_id_of_code[ncode])
                assert ncount_id >= 0
                keep_out_count.append(ncount_id)
                keep_out_prob.append(float(p))
            keep_out_offset[kid + 1] = int(len(keep_out_count))

        self._keep_hist = keep_hist
        self._keep_sum = keep_sum

        self._count_keep_offset = count_keep_offset
        self._count_keep_id = np.asarray(count_keep_ids, dtype=np.int32)

        self._keep_out_offset = keep_out_offset
        self._keep_out_count_id = np.asarray(keep_out_count, dtype=np.int16)
        self._keep_out_prob = np.asarray(keep_out_prob, dtype=np.float64)

        # Per-layer operation counts are static for a fixed table.
        self._count_visits_per_layer = int(n_count)
        self._keep_visits_per_layer = int(self._count_keep_id.shape[0])
        inner_eval = 0
        for pos in range(int(self._count_keep_id.shape[0])):
            kid = int(self._count_keep_id[pos])
            inner_eval += int(self._keep_out_offset[kid + 1] - self._keep_out_offset[kid])
        self._inner_eval_per_layer = int(inner_eval)

    def _build_score_and_next_tables(self) -> None:
        n_count = int(self._count_hist.shape[0])
        n_cat = len(CATEGORY_NAMES)

        score_cat_count = np.empty((n_cat, n_count), dtype=np.int16)
        for cidx in range(n_cat):
            for cid in range(n_count):
                score_cat_count[cidx, cid] = int(score_category_from_counts(cidx, self._count_tuple_list[cid]))

        next_mask = np.empty((self._n_masks, n_cat), dtype=np.uint16)
        for mask in range(self._n_masks):
            for cidx in range(n_cat):
                next_mask[mask, cidx] = np.uint16(mask & ~(1 << cidx))

        next_upper = np.empty((n_cat, self._n_upper, n_count), dtype=np.uint8)
        for cidx in range(n_cat):
            if cidx < 6:
                for upper in range(self._n_upper):
                    for cid in range(n_count):
                        v = int(upper) + int(score_cat_count[cidx, cid])
                        if v > UPPER_BONUS_THRESHOLD:
                            v = UPPER_BONUS_THRESHOLD
                        next_upper[cidx, upper, cid] = np.uint8(v)
            else:
                for upper in range(self._n_upper):
                    next_upper[cidx, upper, :] = np.uint8(upper)

        self._score_cat_count = score_cat_count
        self._next_mask = next_mask
        self._next_upper = next_upper

    def _build_mask_tables(self) -> None:
        self._open_categories_by_mask = [tuple(int(x) for x in available_categories(mask)) for mask in range(self._n_masks)]

        buckets: List[List[int]] = [[] for _ in range(len(CATEGORY_NAMES) + 1)]
        for mask in range(self._n_masks):
            k = _popcount(mask)
            if k <= self.max_open_categories:
                buckets[k].append(int(mask))

        self._masks_by_popcount = [np.asarray(b, dtype=np.int32) for b in buckets]

    def _prepare_future_base(self) -> None:
        self._future.fill(np.nan)
        for upper in range(self._n_upper):
            self._future[0, upper] = float(UPPER_BONUS_REWARD if upper >= UPPER_BONUS_THRESHOLD else 0.0)
        self._max_ready_k = 0

    def _table_signature(self) -> str:
        if self._table_hash is not None:
            return str(self._table_hash)
        self._prepare_tables()
        h = hashlib.sha256()
        h.update(np.asarray([NUM_DICE, self._n_masks, self._n_upper], dtype=np.int64).tobytes(order="C"))
        h.update("|".join(CATEGORY_NAMES).encode("utf-8"))
        arrays = (
            self._count_code,
            self._count_keep_offset,
            self._count_keep_id,
            self._keep_out_offset,
            self._keep_out_count_id,
            self._keep_out_prob,
            self._score_cat_count,
            self._next_mask,
            self._next_upper,
        )
        for arr in arrays:
            h.update(np.asarray(arr).tobytes(order="C"))
        self._table_hash = h.hexdigest()
        return str(self._table_hash)

    def _fill_roll_layers(
        self,
        mask: int,
        upper: int,
        V0: np.ndarray,
        V1: np.ndarray,
        V2: np.ndarray,
        deadline: Optional[float] = None,
    ) -> Tuple[float, float, float, int, int, int]:
        self._check_deadline(deadline)

        cats = self._open_categories_by_mask[int(mask)]
        n_count = int(self._count_hist.shape[0])
        prof = bool(self._profile.enabled)

        v0_sec = 0.0
        v1_sec = 0.0
        v2_sec = 0.0
        keep_visits = 0
        inner_eval = 0
        count_visits_reroll = 0

        # r = 0 layer: score-only branch
        if prof:
            t_v0 = time.perf_counter()
        for cid in range(n_count):
            best = -1e18
            for cidx in cats:
                sc = int(self._score_cat_count[cidx, cid])
                nm = int(self._next_mask[mask, cidx])
                nu = int(self._next_upper[cidx, upper, cid])
                v = float(sc) + float(self._future[nm, nu])
                if v > best:
                    best = v
            V0[cid] = best
        if prof:
            v0_sec = float(time.perf_counter() - t_v0)

        if self._use_numba and _reroll_backup_layer_numba is not None:
            # r = 1 layer
            if prof:
                t_v1 = time.perf_counter()
            _reroll_backup_layer_numba(
                n_count,
                self._count_keep_offset,
                self._count_keep_id,
                self._keep_out_offset,
                self._keep_out_count_id,
                self._keep_out_prob,
                V0,
                V0,
                V1,
            )
            if prof:
                v1_sec = float(time.perf_counter() - t_v1)

            # r = 2 layer
            if prof:
                t_v2 = time.perf_counter()
            _reroll_backup_layer_numba(
                n_count,
                self._count_keep_offset,
                self._count_keep_id,
                self._keep_out_offset,
                self._keep_out_count_id,
                self._keep_out_prob,
                V0,
                V1,
                V2,
            )
            if prof:
                v2_sec = float(time.perf_counter() - t_v2)
                count_visits_reroll = int(2 * self._count_visits_per_layer)
                keep_visits = int(2 * self._keep_visits_per_layer)
                inner_eval = int(2 * self._inner_eval_per_layer)
        else:
            # r = 1 layer
            if prof:
                t_v1 = time.perf_counter()
            for cid in range(n_count):
                best = float(V0[cid])
                p0 = int(self._count_keep_offset[cid])
                p1 = int(self._count_keep_offset[cid + 1])
                if prof:
                    count_visits_reroll += 1
                for p in range(p0, p1):
                    keep_id = int(self._count_keep_id[p])
                    if prof:
                        keep_visits += 1
                    q0 = int(self._keep_out_offset[keep_id])
                    q1 = int(self._keep_out_offset[keep_id + 1])
                    ev = 0.0
                    for q in range(q0, q1):
                        dst = int(self._keep_out_count_id[q])
                        ev += float(self._keep_out_prob[q]) * float(V0[dst])
                        if prof:
                            inner_eval += 1
                    if ev > best:
                        best = ev
                V1[cid] = best
            if prof:
                v1_sec = float(time.perf_counter() - t_v1)

            # r = 2 layer
            if prof:
                t_v2 = time.perf_counter()
            for cid in range(n_count):
                best = float(V0[cid])
                p0 = int(self._count_keep_offset[cid])
                p1 = int(self._count_keep_offset[cid + 1])
                if prof:
                    count_visits_reroll += 1
                for p in range(p0, p1):
                    keep_id = int(self._count_keep_id[p])
                    if prof:
                        keep_visits += 1
                    q0 = int(self._keep_out_offset[keep_id])
                    q1 = int(self._keep_out_offset[keep_id + 1])
                    ev = 0.0
                    for q in range(q0, q1):
                        dst = int(self._keep_out_count_id[q])
                        ev += float(self._keep_out_prob[q]) * float(V1[dst])
                        if prof:
                            inner_eval += 1
                    if ev > best:
                        best = ev
                V2[cid] = best
            if prof:
                v2_sec = float(time.perf_counter() - t_v2)

        return v0_sec, v1_sec, v2_sec, keep_visits, inner_eval, count_visits_reroll

    def _compute_level(self, k: int, deadline: Optional[float] = None) -> None:
        if k <= 0:
            return

        prof = bool(self._profile.enabled)
        n_count = int(self._count_hist.shape[0])
        V0 = np.empty((n_count,), dtype=np.float64)
        V1 = np.empty((n_count,), dtype=np.float64)
        V2 = np.empty((n_count,), dtype=np.float64)

        for mask in self._masks_by_popcount[k]:
            m = int(mask)
            for upper in range(self._n_upper):
                self._check_deadline(deadline)
                state_start = time.perf_counter() if prof else 0.0
                v0_sec, v1_sec, v2_sec, keep_visits, inner_eval, count_visits_reroll = self._fill_roll_layers(
                    mask=m,
                    upper=upper,
                    V0=V0,
                    V1=V1,
                    V2=V2,
                    deadline=deadline,
                )

                t_fagg = time.perf_counter() if prof else 0.0
                ev = 0.0
                for i in range(int(self._start_count_ids.shape[0])):
                    cid = int(self._start_count_ids[i])
                    ev += float(self._start_probs[i]) * float(V2[cid])
                self._future[m, upper] = float(ev)

                if prof:
                    f_agg_sec = float(time.perf_counter() - t_fagg)
                    total_state_sec = float(time.perf_counter() - state_start)
                    main_sec = float(v0_sec + v1_sec + v2_sec + f_agg_sec)
                    overhead_sec = float(total_state_sec - main_sec)
                    if overhead_sec < 0.0:
                        overhead_sec = 0.0

                    self._profile.total_compute_sec += total_state_sec
                    self._profile.v0_sec += float(v0_sec)
                    self._profile.v1_sec += float(v1_sec)
                    self._profile.v2_sec += float(v2_sec)
                    self._profile.f_agg_sec += float(f_agg_sec)
                    self._profile.lookup_overhead_sec += float(overhead_sec)
                    self._profile.states_evaluated += 1
                    self._profile.keep_visits_total += int(keep_visits)
                    self._profile.inner_eval_total += int(inner_eval)
                    self._profile.count_visits_reroll_layers += int(count_visits_reroll)

    def _ensure_ready(self, mask: int, deadline: Optional[float] = None) -> None:
        self._prepare_tables()

        k = _popcount(mask)
        if k > int(self.max_open_categories):
            raise CacheMissError("state exceeds max_open_categories")

        if self._max_ready_k < 0:
            self._prepare_future_base()

        for kk in range(int(self._max_ready_k) + 1, k + 1):
            self._compute_level(kk, deadline=deadline)
            self._max_ready_k = int(kk)

    @staticmethod
    def _indices_for_keep_counts(dice_values: List[int], keep: Counts) -> List[int]:
        need = list(int(x) for x in keep)
        kept: List[int] = []
        for i, v in enumerate(dice_values, start=1):
            face = int(v) - 1
            if 0 <= face < 6 and need[face] > 0:
                kept.append(i)
                need[face] -= 1
        return kept

    def _count_id_from_counts(self, counts: Counts) -> int:
        code = _encode6(counts)
        cid = int(self._count_id_of_code[code])
        if cid < 0:
            raise ValueError(f"invalid count state: {counts}")
        return cid

    def _best_action_from_layers(
        self,
        mask: int,
        upper: int,
        count_id: int,
        rerolls_left: int,
        V0: np.ndarray,
        V1: np.ndarray,
    ) -> Tuple[Action, float]:
        best_action: Action = ("score", 12)
        best_value = -1e18

        cats = self._open_categories_by_mask[int(mask)]

        for cidx in cats:
            sc = int(self._score_cat_count[cidx, count_id])
            nm = int(self._next_mask[mask, cidx])
            nu = int(self._next_upper[cidx, upper, count_id])
            v = float(sc) + float(self._future[nm, nu])
            if v > best_value:
                best_value = v
                best_action = ("score", int(cidx))

        if rerolls_left > 0:
            src = V0 if int(rerolls_left) == 1 else V1
            p0 = int(self._count_keep_offset[count_id])
            p1 = int(self._count_keep_offset[count_id + 1])
            for p in range(p0, p1):
                keep_id = int(self._count_keep_id[p])
                q0 = int(self._keep_out_offset[keep_id])
                q1 = int(self._keep_out_offset[keep_id + 1])
                ev = 0.0
                for q in range(q0, q1):
                    dst = int(self._keep_out_count_id[q])
                    ev += float(self._keep_out_prob[q]) * float(src[dst])
                if ev > best_value:
                    best_value = ev
                    best_action = ("reroll", int(keep_id))

        return best_action, float(best_value)

    def warm_future_state(self, mask: int, upper_sum: int, deadline: Optional[float] = None) -> float:
        m = int(mask)
        if m < 0 or m >= self._n_masks:
            raise ValueError("mask out of range")
        u = int(max(0, min(UPPER_BONUS_THRESHOLD, int(upper_sum))))
        self._ensure_ready(mask=m, deadline=deadline)
        return float(self._future[m, u])

    def warm_future_states(
        self,
        states: Iterable[Tuple[int, int]],
        deadline_per_state_ms: float = 0.0,
    ) -> int:
        done = 0
        for mask, upper_sum in states:
            deadline = None
            if float(deadline_per_state_ms) > 0.0:
                deadline = time.perf_counter() + (float(deadline_per_state_ms) / 1000.0)
            self.warm_future_state(mask=mask, upper_sum=upper_sum, deadline=deadline)
            done += 1
        return int(done)

    def reset_profile(self) -> None:
        self._profile.reset_runtime()

    def profile_report(self) -> dict:
        self._prepare_tables()

        stage_total = float(
            self._profile.v0_sec
            + self._profile.v1_sec
            + self._profile.v2_sec
            + self._profile.f_agg_sec
            + self._profile.lookup_overhead_sec
        )
        pct_denom = stage_total if stage_total > 0.0 else 1.0

        avg_keeps_dynamic = 0.0
        if int(self._profile.count_visits_reroll_layers) > 0:
            avg_keeps_dynamic = float(self._profile.keep_visits_total) / float(self._profile.count_visits_reroll_layers)

        avg_fanout_dynamic = 0.0
        if int(self._profile.keep_visits_total) > 0:
            avg_fanout_dynamic = float(self._profile.inner_eval_total) / float(self._profile.keep_visits_total)

        n_count = int(self._count_hist.shape[0]) if int(self._count_hist.shape[0]) > 0 else 1
        n_keep = int(self._keep_hist.shape[0]) if int(self._keep_hist.shape[0]) > 0 else 1
        avg_keeps_static = float(self._count_keep_id.shape[0]) / float(n_count)
        avg_fanout_static = float(self._keep_out_count_id.shape[0]) / float(n_keep)

        return {
            "enabled": bool(self._profile.enabled),
            "table_build_sec": float(self._profile.table_build_sec),
            "total_compute_sec": float(self._profile.total_compute_sec),
            "stage_times_sec": {
                "v0": float(self._profile.v0_sec),
                "v1": float(self._profile.v1_sec),
                "v2": float(self._profile.v2_sec),
                "f_aggregation": float(self._profile.f_agg_sec),
                "table_lookup_overhead": float(self._profile.lookup_overhead_sec),
            },
            "stage_percent": {
                "v0": float(100.0 * self._profile.v0_sec / pct_denom),
                "v1": float(100.0 * self._profile.v1_sec / pct_denom),
                "v2": float(100.0 * self._profile.v2_sec / pct_denom),
                "f_aggregation": float(100.0 * self._profile.f_agg_sec / pct_denom),
                "table_lookup_overhead": float(100.0 * self._profile.lookup_overhead_sec / pct_denom),
            },
            "states_evaluated": int(self._profile.states_evaluated),
            "operation_stats": {
                "inner_eval_total": int(self._profile.inner_eval_total),
                "keep_visits_total": int(self._profile.keep_visits_total),
                "count_visits_reroll_layers": int(self._profile.count_visits_reroll_layers),
                "avg_keeps_per_count_dynamic": float(avg_keeps_dynamic),
                "avg_transition_fanout_per_keep_dynamic": float(avg_fanout_dynamic),
                "avg_keeps_per_count_static": float(avg_keeps_static),
                "avg_transition_fanout_per_keep_static": float(avg_fanout_static),
            },
        }

    def roll_value(
        self,
        mask: int,
        upper_sum: int,
        counts: Counts,
        rerolls_left: int,
        deadline: Optional[float] = None,
    ) -> float:
        r = int(rerolls_left)
        if r < 0 or r > 2:
            raise ValueError("rerolls_left must be in [0,2]")

        m = int(mask)
        u = int(max(0, min(UPPER_BONUS_THRESHOLD, int(upper_sum))))
        self._ensure_ready(mask=m, deadline=deadline)
        cid = self._count_id_from_counts(counts)

        n_count = int(self._count_hist.shape[0])
        V0 = np.empty((n_count,), dtype=np.float64)
        V1 = np.empty((n_count,), dtype=np.float64)
        V2 = np.empty((n_count,), dtype=np.float64)
        self._fill_roll_layers(mask=m, upper=u, V0=V0, V1=V1, V2=V2, deadline=deadline)

        if r == 0:
            return float(V0[cid])
        if r == 1:
            return float(V1[cid])
        return float(V2[cid])

    def best_action(
        self,
        mask: int,
        upper_sum: int,
        counts: Counts,
        rerolls_left: int,
        deadline: Optional[float] = None,
    ) -> Tuple[Action, float]:
        r = int(rerolls_left)
        if r < 0 or r > 2:
            raise ValueError("rerolls_left must be in [0,2]")

        m = int(mask)
        u = int(max(0, min(UPPER_BONUS_THRESHOLD, int(upper_sum))))
        self._ensure_ready(mask=m, deadline=deadline)
        cid = self._count_id_from_counts(counts)

        n_count = int(self._count_hist.shape[0])
        V0 = np.empty((n_count,), dtype=np.float64)
        V1 = np.empty((n_count,), dtype=np.float64)
        V2 = np.empty((n_count,), dtype=np.float64)
        self._fill_roll_layers(mask=m, upper=u, V0=V0, V1=V1, V2=V2, deadline=deadline)

        action, value = self._best_action_from_layers(
            mask=m,
            upper=u,
            count_id=cid,
            rerolls_left=r,
            V0=V0,
            V1=V1,
        )

        if action[0] == "reroll":
            keep_id = int(action[1])  # type: ignore[index]
            keep = tuple(int(x) for x in self._keep_hist[keep_id, :])
            return ("reroll", keep), float(value)
        return ("score", int(action[1])), float(value)

    def recommend_exact(
        self,
        scorecard: np.ndarray,
        dice_values: List[int],
        rerolls_left: int,
        deadline: Optional[float] = None,
    ) -> Optional[dict]:
        mask, upper_sum = scorecard_to_mask_and_upper(scorecard)
        if _popcount(mask) > int(self.max_open_categories):
            return None

        counts = counts_from_dice_values(dice_values)
        start = time.perf_counter()

        action, ev = self.best_action(
            mask=mask,
            upper_sum=upper_sum,
            counts=counts,
            rerolls_left=int(rerolls_left),
            deadline=deadline,
        )

        elapsed = time.perf_counter() - start

        if action[0] == "score":
            cidx = int(action[1])  # type: ignore[index]
            sc = int(score_category_from_counts(cidx, counts))
            return {
                "action_type": "select",
                "category_index": cidx,
                "category_key": CATEGORY_NAMES[cidx],
                "category_ko": CATEGORY_LABELS_KO[cidx],
                "predicted_score_now": int(sc),
                "expected_value": float(ev),
                "elapsed_sec": float(elapsed),
            }

        keep = action[1]  # type: ignore[index]
        assert isinstance(keep, tuple)
        keep_indices = self._indices_for_keep_counts(dice_values, keep)
        reroll_indices = [i for i in range(1, NUM_DICE + 1) if i not in keep_indices]
        keep_values = [int(dice_values[i - 1]) for i in keep_indices]
        reroll_values = [int(dice_values[i - 1]) for i in reroll_indices]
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
            "elapsed_sec": float(elapsed),
        }

    def stats(self) -> ArrayDPStats:
        self._prepare_tables()
        future_states = 0
        for k in range(min(self._max_ready_k, self.max_open_categories) + 1):
            future_states += int(self._masks_by_popcount[k].shape[0]) * int(self._n_upper)
        return ArrayDPStats(
            max_ready_open_categories=int(self._max_ready_k),
            future_states_computed=int(max(0, future_states)),
            count_states=int(self._count_hist.shape[0]),
            keep_patterns=int(self._keep_hist.shape[0]),
            keep_out_terms=int(self._keep_out_count_id.shape[0]),
            count_keep_terms=int(self._count_keep_id.shape[0]),
        )


class ArrayLazyDPSolver(ArrayExactDPSolver):
    """
    Exact lazy DP solver.

    - Computes F(mask, upper) on-demand only.
    - Reuses the same ndarray kernels/tables as ArrayExactDPSolver.
    - Caches future states and per-(mask,upper) local reroll layers.
    """

    def __init__(
        self,
        max_open_categories: int = len(CATEGORY_NAMES),
        full_upper_mode: bool = True,
        enable_profiling: bool = False,
        use_numba: Optional[bool] = None,
    ) -> None:
        super().__init__(
            max_open_categories=int(max_open_categories),
            full_upper_mode=bool(full_upper_mode),
            enable_profiling=bool(enable_profiling),
            use_numba=use_numba,
        )
        self._roll_layer_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._future_requests = 0
        self._future_hits = 0
        self._future_misses = 0
        self._roll_requests = 0
        self._roll_hits = 0
        self._roll_misses = 0
        self._default_cache_path = "artifacts/lazy_cache_seeded.npz"

    def _state_key(self, mask: int, upper: int) -> int:
        return (int(mask) * int(self._n_upper)) + int(upper)

    def reset_lazy_caches(self) -> None:
        self._prepare_tables()
        self._prepare_future_base()
        self._roll_layer_cache.clear()
        self._future_requests = 0
        self._future_hits = 0
        self._future_misses = 0
        self._roll_requests = 0
        self._roll_hits = 0
        self._roll_misses = 0

    def _resolve_cache_path(self, path: Optional[str]) -> str:
        raw = str(path).strip() if path is not None else ""
        if not raw:
            raw = str(self._default_cache_path)
        return raw

    def save_persistent_cache(
        self,
        path: Optional[str] = None,
        include_roll_layers: bool = True,
    ) -> bool:
        self._prepare_tables()
        target = self._resolve_cache_path(path)
        n_count = int(self._count_hist.shape[0])
        roll_keys = np.empty((0,), dtype=np.int64)
        roll_layers = np.empty((0, 3, n_count), dtype=np.float64)
        if bool(include_roll_layers) and self._roll_layer_cache:
            key_list = sorted(int(k) for k in self._roll_layer_cache.keys())
            roll_keys = np.asarray(key_list, dtype=np.int64)
            roll_layers = np.empty((len(key_list), 3, n_count), dtype=np.float64)
            for i, key in enumerate(key_list):
                v0, v1, v2 = self._roll_layer_cache[int(key)]
                roll_layers[i, 0, :] = np.asarray(v0, dtype=np.float64)
                roll_layers[i, 1, :] = np.asarray(v1, dtype=np.float64)
                roll_layers[i, 2, :] = np.asarray(v2, dtype=np.float64)
        try:
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            np.savez_compressed(
                target,
                cache_version=np.asarray([int(self._cache_version)], dtype=np.int32),
                table_hash=np.asarray([str(self._table_signature())]),
                n_masks=np.asarray([int(self._n_masks)], dtype=np.int32),
                n_upper=np.asarray([int(self._n_upper)], dtype=np.int32),
                max_open=np.asarray([int(self.max_open_categories)], dtype=np.int16),
                future=np.asarray(self._future, dtype=np.float64),
                roll_keys=roll_keys,
                roll_layers=roll_layers,
            )
            return True
        except Exception:
            return False

    def load_persistent_cache(self, path: Optional[str] = None) -> bool:
        self._prepare_tables()
        target = self._resolve_cache_path(path)
        if not os.path.exists(target):
            return False

        required = {"cache_version", "table_hash", "future"}
        n_count = int(self._count_hist.shape[0])
        try:
            with np.load(target, allow_pickle=False) as payload:
                keys = set(str(k) for k in payload.files)
                if not required.issubset(keys):
                    return False

                version = int(np.asarray(payload["cache_version"]).reshape(-1)[0])
                if version != int(self._cache_version):
                    return False

                table_hash = str(np.asarray(payload["table_hash"]).reshape(-1)[0])
                if table_hash != str(self._table_signature()):
                    return False

                if "n_masks" in keys:
                    n_masks_cached = int(np.asarray(payload["n_masks"]).reshape(-1)[0])
                    if n_masks_cached != int(self._n_masks):
                        return False
                if "n_upper" in keys:
                    n_upper_cached = int(np.asarray(payload["n_upper"]).reshape(-1)[0])
                    if n_upper_cached != int(self._n_upper):
                        return False

                future = np.asarray(payload["future"], dtype=np.float64)
                if future.shape != self._future.shape:
                    return False

                if "roll_keys" in keys and "roll_layers" in keys:
                    roll_keys = np.asarray(payload["roll_keys"], dtype=np.int64).reshape(-1)
                    roll_layers = np.asarray(payload["roll_layers"], dtype=np.float64)
                else:
                    roll_keys = np.empty((0,), dtype=np.int64)
                    roll_layers = np.empty((0, 3, n_count), dtype=np.float64)

                if roll_layers.ndim != 3 or int(roll_layers.shape[1]) != 3 or int(roll_layers.shape[2]) != n_count:
                    return False
                if int(roll_layers.shape[0]) != int(roll_keys.shape[0]):
                    return False
        except Exception:
            return False

        self.reset_lazy_caches()
        self._future[:, :] = future
        # Base state is canonical and should not depend on cache contents.
        for upper in range(self._n_upper):
            self._future[0, upper] = float(UPPER_BONUS_REWARD if upper >= UPPER_BONUS_THRESHOLD else 0.0)

        self._roll_layer_cache.clear()
        for i in range(int(roll_keys.shape[0])):
            key = int(roll_keys[i])
            layers = roll_layers[i, :, :]
            self._roll_layer_cache[key] = (
                np.asarray(layers[0, :], dtype=np.float64).copy(),
                np.asarray(layers[1, :], dtype=np.float64).copy(),
                np.asarray(layers[2, :], dtype=np.float64).copy(),
            )
        return True

    def _validate_state(self, mask: int, upper_sum: int) -> Tuple[int, int]:
        m = int(mask)
        if m < 0 or m >= self._n_masks:
            raise ValueError("mask out of range")
        if _popcount(m) > int(self.max_open_categories):
            raise CacheMissError("state exceeds max_open_categories")
        u = int(max(0, min(UPPER_BONUS_THRESHOLD, int(upper_sum))))
        return m, u

    def _accumulate_profile_layers(
        self,
        total_state_sec: float,
        v0_sec: float,
        v1_sec: float,
        v2_sec: float,
        keep_visits: int,
        inner_eval: int,
        count_visits_reroll: int,
    ) -> None:
        if not bool(self._profile.enabled):
            return
        main_sec = float(v0_sec + v1_sec + v2_sec)
        overhead_sec = float(total_state_sec - main_sec)
        if overhead_sec < 0.0:
            overhead_sec = 0.0
        self._profile.total_compute_sec += float(total_state_sec)
        self._profile.v0_sec += float(v0_sec)
        self._profile.v1_sec += float(v1_sec)
        self._profile.v2_sec += float(v2_sec)
        self._profile.lookup_overhead_sec += float(overhead_sec)
        self._profile.states_evaluated += 1
        self._profile.keep_visits_total += int(keep_visits)
        self._profile.inner_eval_total += int(inner_eval)
        self._profile.count_visits_reroll_layers += int(count_visits_reroll)

    def _compute_roll_layers(
        self,
        mask: int,
        upper: int,
        deadline: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._check_deadline(deadline)
        m, u = self._validate_state(mask=mask, upper_sum=upper)

        n_count = int(self._count_hist.shape[0])
        cats = self._open_categories_by_mask[m]

        # Resolve all score-branch future dependencies first.
        for cidx in cats:
            self._check_deadline(deadline)
            nm = int(self._next_mask[m, cidx])
            seen_upper = np.zeros((self._n_upper,), dtype=np.uint8)
            nu_row = self._next_upper[cidx, u, :]
            for cid in range(n_count):
                nu = int(nu_row[cid])
                if int(seen_upper[nu]) != 0:
                    continue
                seen_upper[nu] = np.uint8(1)
                self._future_value(mask=nm, upper_sum=nu, deadline=deadline)

        V0 = np.empty((n_count,), dtype=np.float64)
        V1 = np.empty((n_count,), dtype=np.float64)
        V2 = np.empty((n_count,), dtype=np.float64)

        state_start = time.perf_counter() if bool(self._profile.enabled) else 0.0
        v0_sec, v1_sec, v2_sec, keep_visits, inner_eval, count_visits_reroll = self._fill_roll_layers(
            mask=m,
            upper=u,
            V0=V0,
            V1=V1,
            V2=V2,
            deadline=deadline,
        )
        if bool(self._profile.enabled):
            total_state_sec = float(time.perf_counter() - state_start)
            self._accumulate_profile_layers(
                total_state_sec=total_state_sec,
                v0_sec=v0_sec,
                v1_sec=v1_sec,
                v2_sec=v2_sec,
                keep_visits=keep_visits,
                inner_eval=inner_eval,
                count_visits_reroll=count_visits_reroll,
            )
        return V0, V1, V2

    def _get_roll_layers(
        self,
        mask: int,
        upper_sum: int,
        deadline: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._prepare_tables()
        m, u = self._validate_state(mask=mask, upper_sum=upper_sum)

        self._roll_requests += 1
        key = self._state_key(m, u)
        cached = self._roll_layer_cache.get(key)
        if cached is not None:
            self._roll_hits += 1
            return cached

        self._roll_misses += 1
        layers = self._compute_roll_layers(mask=m, upper=u, deadline=deadline)
        self._roll_layer_cache[key] = layers
        return layers

    def _future_value(self, mask: int, upper_sum: int, deadline: Optional[float] = None) -> float:
        self._prepare_tables()
        self._check_deadline(deadline)
        m, u = self._validate_state(mask=mask, upper_sum=upper_sum)

        self._future_requests += 1
        cached = float(self._future[m, u])
        if not math.isnan(cached):
            self._future_hits += 1
            return float(cached)

        self._future_misses += 1
        _V0, _V1, V2 = self._get_roll_layers(mask=m, upper_sum=u, deadline=deadline)

        t_fagg = time.perf_counter() if bool(self._profile.enabled) else 0.0
        ev = 0.0
        for i in range(int(self._start_count_ids.shape[0])):
            cid = int(self._start_count_ids[i])
            ev += float(self._start_probs[i]) * float(V2[cid])
        self._future[m, u] = float(ev)

        if bool(self._profile.enabled):
            f_agg_sec = float(time.perf_counter() - t_fagg)
            self._profile.f_agg_sec += float(f_agg_sec)
            self._profile.total_compute_sec += float(f_agg_sec)
        return float(ev)

    def warm_future_state(self, mask: int, upper_sum: int, deadline: Optional[float] = None) -> float:
        return float(self._future_value(mask=int(mask), upper_sum=int(upper_sum), deadline=deadline))

    def warm_future_states(
        self,
        states: Iterable[Tuple[int, int]],
        deadline_per_state_ms: float = 0.0,
    ) -> int:
        done = 0
        for mask, upper_sum in states:
            deadline = None
            if float(deadline_per_state_ms) > 0.0:
                deadline = time.perf_counter() + (float(deadline_per_state_ms) / 1000.0)
            self.warm_future_state(mask=mask, upper_sum=upper_sum, deadline=deadline)
            done += 1
        return int(done)

    def roll_value(
        self,
        mask: int,
        upper_sum: int,
        counts: Counts,
        rerolls_left: int,
        deadline: Optional[float] = None,
    ) -> float:
        r = int(rerolls_left)
        if r < 0 or r > 2:
            raise ValueError("rerolls_left must be in [0,2]")

        self._prepare_tables()
        m, u = self._validate_state(mask=mask, upper_sum=upper_sum)
        cid = self._count_id_from_counts(counts)
        V0, V1, V2 = self._get_roll_layers(mask=m, upper_sum=u, deadline=deadline)
        if r == 0:
            return float(V0[cid])
        if r == 1:
            return float(V1[cid])
        return float(V2[cid])

    def best_action(
        self,
        mask: int,
        upper_sum: int,
        counts: Counts,
        rerolls_left: int,
        deadline: Optional[float] = None,
    ) -> Tuple[Action, float]:
        r = int(rerolls_left)
        if r < 0 or r > 2:
            raise ValueError("rerolls_left must be in [0,2]")

        self._prepare_tables()
        m, u = self._validate_state(mask=mask, upper_sum=upper_sum)
        cid = self._count_id_from_counts(counts)
        V0, V1, _V2 = self._get_roll_layers(mask=m, upper_sum=u, deadline=deadline)
        action, value = self._best_action_from_layers(
            mask=m,
            upper=u,
            count_id=cid,
            rerolls_left=r,
            V0=V0,
            V1=V1,
        )
        if action[0] == "reroll":
            keep_id = int(action[1])  # type: ignore[index]
            keep = tuple(int(x) for x in self._keep_hist[keep_id, :])
            return ("reroll", keep), float(value)
        return ("score", int(action[1])), float(value)

    def recommend_exact(
        self,
        scorecard: np.ndarray,
        dice_values: List[int],
        rerolls_left: int,
        deadline: Optional[float] = None,
    ) -> Optional[dict]:
        mask, upper_sum = scorecard_to_mask_and_upper(scorecard)
        if _popcount(mask) > int(self.max_open_categories):
            return None

        counts = counts_from_dice_values(dice_values)
        start = time.perf_counter()
        action, ev = self.best_action(
            mask=mask,
            upper_sum=upper_sum,
            counts=counts,
            rerolls_left=int(rerolls_left),
            deadline=deadline,
        )
        elapsed = float(time.perf_counter() - start)
        cache = self.cache_stats()

        if action[0] == "score":
            cidx = int(action[1])  # type: ignore[index]
            sc = int(score_category_from_counts(cidx, counts))
            return {
                "action_type": "select",
                "category_index": cidx,
                "category_key": CATEGORY_NAMES[cidx],
                "category_ko": CATEGORY_LABELS_KO[cidx],
                "predicted_score_now": int(sc),
                "expected_value": float(ev),
                "elapsed_sec": float(elapsed),
                "cache_future_hit_rate": float(cache.future_hit_rate),
                "cache_roll_hit_rate": float(cache.roll_hit_rate),
            }

        keep = action[1]  # type: ignore[index]
        assert isinstance(keep, tuple)
        keep_indices = self._indices_for_keep_counts(dice_values, keep)
        reroll_indices = [i for i in range(1, NUM_DICE + 1) if i not in keep_indices]
        keep_values = [int(dice_values[i - 1]) for i in keep_indices]
        reroll_values = [int(dice_values[i - 1]) for i in reroll_indices]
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
            "elapsed_sec": float(elapsed),
            "cache_future_hit_rate": float(cache.future_hit_rate),
            "cache_roll_hit_rate": float(cache.roll_hit_rate),
        }

    def cache_stats(self) -> ArrayLazyCacheStats:
        self._prepare_tables()
        future_cached = int(np.count_nonzero(~np.isnan(self._future)))
        return ArrayLazyCacheStats(
            future_requests=int(self._future_requests),
            future_hits=int(self._future_hits),
            future_misses=int(self._future_misses),
            roll_requests=int(self._roll_requests),
            roll_hits=int(self._roll_hits),
            roll_misses=int(self._roll_misses),
            future_cached_states=int(future_cached),
            roll_cached_states=int(len(self._roll_layer_cache)),
        )

    def cache_stats_dict(self) -> Dict[str, float]:
        st = self.cache_stats()
        return {
            "future_requests": float(st.future_requests),
            "future_hits": float(st.future_hits),
            "future_misses": float(st.future_misses),
            "future_hit_rate": float(st.future_hit_rate),
            "future_cached_states": float(st.future_cached_states),
            "roll_requests": float(st.roll_requests),
            "roll_hits": float(st.roll_hits),
            "roll_misses": float(st.roll_misses),
            "roll_hit_rate": float(st.roll_hit_rate),
            "roll_cached_states": float(st.roll_cached_states),
        }

    def stats(self) -> ArrayDPStats:
        self._prepare_tables()
        mask_ready = -1
        future_states = int(np.count_nonzero(~np.isnan(self._future)))
        if future_states > 0:
            ready_masks = np.argwhere(np.any(~np.isnan(self._future), axis=1)).reshape(-1)
            for mask in ready_masks:
                pc = _popcount(int(mask))
                if pc > mask_ready:
                    mask_ready = int(pc)
        return ArrayDPStats(
            max_ready_open_categories=int(mask_ready),
            future_states_computed=int(max(0, future_states)),
            count_states=int(self._count_hist.shape[0]),
            keep_patterns=int(self._keep_hist.shape[0]),
            keep_out_terms=int(self._keep_out_count_id.shape[0]),
            count_keep_terms=int(self._count_keep_id.shape[0]),
        )


class ArrayLazyYachtPolicy:
    """
    Runtime policy wrapper for ArrayLazyDPSolver.
    """

    def __init__(
        self,
        max_open_categories: int = len(CATEGORY_NAMES),
        solver: Optional[ArrayLazyDPSolver] = None,
        use_numba: Optional[bool] = None,
        cache_path: str = "artifacts/lazy_cache_seeded.npz",
        load_persistent_cache: bool = False,
    ) -> None:
        self.solver = solver or ArrayLazyDPSolver(
            max_open_categories=int(max_open_categories),
            full_upper_mode=True,
            use_numba=use_numba,
        )
        self.cache_path = str(cache_path)
        self.cache_loaded = False
        if bool(load_persistent_cache):
            self.cache_loaded = bool(self.solver.load_persistent_cache(path=self.cache_path))

    def save_persistent_cache(self, path: Optional[str] = None, include_roll_layers: bool = True) -> bool:
        target = str(path) if path is not None else str(self.cache_path)
        return bool(self.solver.save_persistent_cache(path=target, include_roll_layers=include_roll_layers))

    @staticmethod
    def _canonical_dice_from_counts(counts: Counts) -> List[int]:
        out: List[int] = []
        for face, n in enumerate(counts, start=1):
            out.extend([int(face)] * int(n))
        if len(out) != NUM_DICE:
            raise ValueError("dice counts must sum to 5")
        return out

    @staticmethod
    def _normalize_counts(dice_counts: Sequence[int]) -> Counts:
        if len(dice_counts) != 6:
            raise ValueError("dice_counts must have length 6")
        out = tuple(int(max(0, x)) for x in dice_counts)
        if int(sum(out)) != NUM_DICE:
            raise ValueError("sum(dice_counts) must be 5")
        return out  # type: ignore[return-value]

    def _cache_snapshot(self) -> Dict[str, object]:
        st = self.solver.cache_stats()
        return {
            "numba_enabled": bool(self.solver.numba_enabled),
            "future_requests": int(st.future_requests),
            "future_hits": int(st.future_hits),
            "future_misses": int(st.future_misses),
            "future_hit_rate": float(st.future_hit_rate),
            "future_cached_states": int(st.future_cached_states),
            "roll_requests": int(st.roll_requests),
            "roll_hits": int(st.roll_hits),
            "roll_misses": int(st.roll_misses),
            "roll_hit_rate": float(st.roll_hit_rate),
            "roll_cached_states": int(st.roll_cached_states),
        }

    def recommend_from_counts(
        self,
        scorecard: np.ndarray,
        dice_counts: Sequence[int],
        rerolls_left: int,
        deadline: Optional[float] = None,
    ) -> Optional[Dict[str, object]]:
        mask, upper_sum = scorecard_to_mask_and_upper(scorecard)
        if _popcount(mask) > int(self.solver.max_open_categories):
            return None

        counts = self._normalize_counts(dice_counts)
        start = time.perf_counter()
        action, ev = self.solver.best_action(
            mask=mask,
            upper_sum=upper_sum,
            counts=counts,
            rerolls_left=int(rerolls_left),
            deadline=deadline,
        )
        elapsed = float(time.perf_counter() - start)
        out: Dict[str, object] = {
            "expected_value": float(ev),
            "elapsed_sec": float(elapsed),
            "decision_latency_ms": float(elapsed * 1000.0),
            "cache_stats": self._cache_snapshot(),
        }
        if action[0] == "score":
            cidx = int(action[1])  # type: ignore[index]
            sc = int(score_category_from_counts(cidx, counts))
            out.update(
                {
                    "action_type": "select",
                    "category_index": int(cidx),
                    "category_key": CATEGORY_NAMES[cidx],
                    "category_ko": CATEGORY_LABELS_KO[cidx],
                    "predicted_score_now": int(sc),
                }
            )
            return out

        keep = action[1]  # type: ignore[index]
        assert isinstance(keep, tuple)
        canonical_dice = self._canonical_dice_from_counts(counts)
        keep_indices = ArrayExactDPSolver._indices_for_keep_counts(canonical_dice, keep)
        keep_mask = 0
        for idx in keep_indices:
            keep_mask |= 1 << (idx - 1)
        out.update(
            {
                "action_type": "roll",
                "keep_counts": tuple(int(x) for x in keep),
                "keep_indices_canonical": keep_indices,
                "keep_mask": int(keep_mask),
                "canonical_dice_values": canonical_dice,
            }
        )
        return out

    def recommend(
        self,
        scorecard: np.ndarray,
        dice_values: List[int],
        rerolls_left: int,
        first_roll_required: bool = False,
        deadline: Optional[float] = None,
    ) -> Dict[str, object]:
        if bool(first_roll_required):
            return {
                "action_type": "roll",
                "first_roll_required": True,
                "keep_indices": [],
                "reroll_indices": [1, 2, 3, 4, 5],
                "keep_mask": 0,
                "expected_value": 0.0,
                "elapsed_sec": 0.0,
                "decision_latency_ms": 0.0,
                "cache_stats": self._cache_snapshot(),
                "policy_source": "array_lazy_exact",
            }

        start = time.perf_counter()
        rec = self.solver.recommend_exact(
            scorecard=scorecard,
            dice_values=list(dice_values),
            rerolls_left=int(rerolls_left),
            deadline=deadline,
        )
        if rec is None:
            raise CacheMissError("state exceeds max_open_categories")
        elapsed = float(time.perf_counter() - start)
        rec["decision_latency_ms"] = float(elapsed * 1000.0)
        rec["cache_stats"] = self._cache_snapshot()
        rec["policy_source"] = "array_lazy_exact"
        return rec

    def cache_stats(self) -> ArrayLazyCacheStats:
        return self.solver.cache_stats()
