from __future__ import annotations

import argparse
import math
import time
from typing import Dict

from core.array_dp_policy import ArrayLazyYachtPolicy
from core.yacht_core import NUM_CATEGORIES


def _health_snapshot(policy: ArrayLazyYachtPolicy) -> Dict[str, int]:
    out = {
        "future_cached": 0,
        "roll_cached": 0,
        "start_state_ready": 0,
        "healthy": 0,
    }
    try:
        st = policy.cache_stats()
        future_cached = int(getattr(st, "future_cached_states", 0))
        roll_cached = int(getattr(st, "roll_cached_states", 0))
        start_mask = int((1 << int(NUM_CATEGORIES)) - 1)
        start_ready = 0
        try:
            start_v = float(policy.solver._future[start_mask, 0])
            start_ready = 0 if math.isnan(start_v) else 1
        except Exception:
            start_ready = 0
        healthy = 1 if (start_ready == 1 and (future_cached > 64 or roll_cached > 0)) else 0
        out.update(
            {
                "future_cached": int(future_cached),
                "roll_cached": int(roll_cached),
                "start_state_ready": int(start_ready),
                "healthy": int(healthy),
            }
        )
    except Exception:
        pass
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prime exact lazy DP cache for full13 start state.")
    p.add_argument("--cache-path", default="artifacts/lazy_cache_full13_seeded.npz")
    p.add_argument("--timeout-seconds", type=float, default=0.0, help="0 means no timeout")
    p.add_argument("--step-seconds", type=float, default=3.0, help="deadline slice per warm call")
    p.add_argument("--autosave-interval", type=float, default=60.0, help="0 to disable periodic save")
    p.add_argument("--force-rebuild", action="store_true", help="ignore existing cache and rebuild from empty state")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cache_path = str(args.cache_path)
    timeout_seconds = float(args.timeout_seconds)
    step_seconds = max(0.5, float(args.step_seconds))
    autosave_interval = max(0.0, float(args.autosave_interval))

    policy = ArrayLazyYachtPolicy(
        max_open_categories=int(NUM_CATEGORIES),
        cache_path=cache_path,
        load_persistent_cache=(not bool(args.force_rebuild)),
    )
    loaded = bool(policy.cache_loaded)
    print(
        f"[prime] cache_path={cache_path} loaded={int(loaded)} "
        f"numba={int(bool(policy.solver.numba_enabled))}"
    )

    before = _health_snapshot(policy)
    print(
        "[prime] before "
        f"future={int(before['future_cached'])} roll={int(before['roll_cached'])} "
        f"start_ready={int(before['start_state_ready'])} healthy={int(before['healthy'])}"
    )

    if int(before["healthy"]) == 1:
        print("[prime] cache already healthy; no work needed")
        return 0

    start_mask = int((1 << int(NUM_CATEGORIES)) - 1)
    t0 = time.perf_counter()
    next_autosave = t0 + autosave_interval if autosave_interval > 0.0 else 0.0
    while True:
        now = time.perf_counter()
        elapsed = float(now - t0)
        if timeout_seconds > 0.0 and elapsed >= timeout_seconds:
            print(f"[prime] timeout elapsed={elapsed:.1f}s")
            break

        deadline = now + step_seconds
        if timeout_seconds > 0.0:
            deadline = min(deadline, t0 + timeout_seconds)
        try:
            policy.solver.warm_future_state(mask=start_mask, upper_sum=0, deadline=deadline)
        except TimeoutError:
            pass

        snap = _health_snapshot(policy)
        print(
            "[prime] progress "
            f"elapsed={float(time.perf_counter() - t0):.1f}s "
            f"future={int(snap['future_cached'])} roll={int(snap['roll_cached'])} "
            f"start_ready={int(snap['start_state_ready'])} healthy={int(snap['healthy'])}"
        )
        if autosave_interval > 0.0 and time.perf_counter() >= next_autosave:
            saved = bool(policy.save_persistent_cache(path=cache_path))
            print(f"[prime] autosave={int(saved)} path={cache_path}")
            next_autosave = time.perf_counter() + autosave_interval

        if int(snap["healthy"]) == 1:
            break

    final_saved = bool(policy.save_persistent_cache(path=cache_path))
    after = _health_snapshot(policy)
    total = float(time.perf_counter() - t0)
    print(
        "[prime] done "
        f"elapsed={total:.2f}s save={int(final_saved)} "
        f"future={int(after['future_cached'])} roll={int(after['roll_cached'])} "
        f"start_ready={int(after['start_state_ready'])} healthy={int(after['healthy'])}"
    )
    return 0 if int(after["healthy"]) == 1 else 2


if __name__ == "__main__":
    raise SystemExit(main())

