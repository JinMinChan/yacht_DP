from __future__ import annotations

from auto_player import parse_args, run


def main() -> int:
    args = parse_args()

    # Manual-start mode: user starts the game, bot only plays.
    args.policy = "exact"
    args.auto_start = False

    # Exact lazy DP cache defaults.
    args.exact_cache_path = "artifacts/lazy_cache_full13_seeded.npz"
    args.exact_no_cache_load = False
    args.exact_save_cache_on_exit = True
    # Keep runtime close to local_rl_bundle style: simple turn-play loop.
    args.select_ws_fallback = True

    print(
        "[auto-exact] mode=manual-start policy=exact "
        f"cache={args.exact_cache_path} "
        f"ws_select_fallback={int(bool(args.select_ws_fallback))}"
    )
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
