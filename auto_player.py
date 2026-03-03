from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, Optional

import numpy as np

try:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright
except Exception:  # pragma: no cover - only used in test environments without Playwright
    class PlaywrightError(Exception):
        pass

    sync_playwright = None

from core.array_dp_policy import ArrayLazyYachtPolicy
from core.live_tracker import LiveYachtTracker, parse_socketio_event, _is_probable_user_id
from core.yacht_core import NUM_CATEGORIES, compute_totals
from core.auto_runtime_helpers import (
    _normalize_inside_indices,
    CATEGORY_INDEX_TO_WS_KEY,
    KOR_MATCH_LEAVE,
    MATCH_URL_RE,
    capture_debug_snapshot,
    click_button_contains,
    click_category_cell,
    click_clickable_contains,
    click_match_leave_confirm,
    click_roll_button,
    click_zero_score_confirm,
    extract_match_id_from_url,
    format_action,
    get_last_category_click_debug,
    human_sleep,
    humanize_inside_transition,
    install_socket_sender,
    is_match_end_screen,
    mark_category_locally_used,
    my_scorecard_filled,
    read_dom_hint,
    reset_tracker_runtime_for_lobby,
    send_selection_action,
    send_inside_selection,
    send_roll_action,
    should_try_leave,
    try_auto_start,
)


def run(args: argparse.Namespace) -> int:
    if sync_playwright is None:
        raise RuntimeError("playwright is not installed. Install with: pip install playwright && playwright install chromium")
    tracker = LiveYachtTracker()
    policy_name = str(args.policy).strip().lower()
    if policy_name != "exact":
        raise ValueError("only --policy exact is supported")
    cache_path = str(getattr(args, "exact_cache_path", "artifacts/lazy_cache_full13_seeded.npz"))
    load_cache = bool(not getattr(args, "exact_no_cache_load", False))
    planner: Any = ArrayLazyYachtPolicy(
        max_open_categories=int(NUM_CATEGORIES),
        cache_path=cache_path,
        load_persistent_cache=load_cache,
    )
    cache_stats = planner.cache_stats()
    print(
        f"[auto] policy=exact cache_path={cache_path} "
        f"cache_loaded={int(bool(getattr(planner, 'cache_loaded', False)))} "
        f"numba={int(bool(getattr(planner.solver, 'numba_enabled', False)))} "
        f"future_cached={int(getattr(cache_stats, 'future_cached_states', 0))} "
        f"roll_cached={int(getattr(cache_stats, 'roll_cached_states', 0))}"
    )

    dirty = True
    last_state_sig: Optional[str] = None
    last_click_at = 0.0
    last_action_guard: Optional[str] = None
    auto_start_enabled = bool(args.auto_start)
    last_auto_start_click = 0.0
    last_status_at = 0.0
    last_filled_notified_match: Optional[str] = None
    observed_match_id: Optional[str] = None
    observed_url_match_id: Optional[str] = None
    seen_in_progress_this_match = False
    finish_seen_at: Optional[float] = None
    leave_sent_for_match_id: Optional[str] = None
    leave_confirmed_for_match_id: Optional[str] = None
    leave_pending_for_match_id: Optional[str] = None
    leave_pending_at = 0.0
    post_leave_hold_until = 0.0
    last_guard_sent_at = 0.0
    last_guard_action = ""
    last_guard_retry_count = 0
    last_rec_for_debug: Optional[Dict[str, Any]] = None

    episode_index = 0
    smooth_episodes = 0
    episode_started_at: Optional[float] = None
    episode_actions = 0
    episode_watchdog_retries = 0
    episode_for_mid: Optional[str] = None
    episode_final_score_logged = False
    episode_opponent_profile_logged = False
    stop_after_summary = False
    debug_shot_last_at = 0.0
    debug_shot_count_episode = 0
    debug_periodic_shot_last_at = 0.0
    debug_periodic_shot_count_episode = 0
    last_dom_hint_error_at = 0.0

    run_started_at = time.time()
    startup_deadline = run_started_at + float(args.startup_timeout) if float(args.startup_timeout) > 0 else None

    with sync_playwright() as p:
        launch_kwargs: Dict[str, Any] = {"headless": args.headless}
        if args.channel and str(args.channel).strip().lower() not in ("none", "null", ""):
            launch_kwargs["channel"] = args.channel
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": 1700, "height": 1100})
        install_socket_sender(page)

        def on_ws(ws):
            def on_frame(direction: str, payload: Any):
                nonlocal dirty
                if isinstance(payload, bytes):
                    return
                raw_text: Optional[str] = None
                if isinstance(payload, str):
                    raw_text = payload
                elif isinstance(payload, dict):
                    for key in ("payload", "text", "data"):
                        v = payload.get(key)
                        if isinstance(v, str):
                            raw_text = v
                            break
                elif payload is not None:
                    try:
                        raw_text = str(payload)
                    except Exception:
                        raw_text = None
                if not raw_text:
                    return
                event, body = parse_socketio_event(raw_text)
                if not event:
                    return
                if tracker.apply_event(event, body, direction):
                    dirty = True

            ws.on("framesent", lambda payload: on_frame("sent", payload))
            ws.on("framereceived", lambda payload: on_frame("recv", payload))

        page.on("websocket", on_ws)
        print(f"[auto] opening {args.url}")
        page.goto(args.url, wait_until="domcontentloaded", timeout=120_000)
        print("[auto] browser opened")
        print("[auto] manual start is okay; with --auto-start it tries guest/random/start")

        def maybe_snapshot(tag: str, rec_obj: Optional[Dict[str, Any]]) -> None:
            nonlocal debug_shot_last_at, debug_shot_count_episode
            if not bool(args.debug_shot_on_fail):
                return
            if debug_shot_count_episode >= int(args.debug_shot_max_per_episode):
                return
            now_ts = time.time()
            if (now_ts - float(debug_shot_last_at)) < float(args.debug_shot_cooldown):
                return
            path = capture_debug_snapshot(
                page=page,
                tracker=tracker,
                rec=rec_obj,
                tag=tag,
                out_dir=str(args.debug_shot_dir),
            )
            if path:
                debug_shot_last_at = now_ts
                debug_shot_count_episode += 1

        def maybe_periodic_snapshot(rec_obj: Optional[Dict[str, Any]]) -> None:
            nonlocal debug_periodic_shot_last_at, debug_periodic_shot_count_episode
            interval = float(args.debug_shot_interval)
            if interval <= 0.0:
                return
            if debug_periodic_shot_count_episode >= int(args.debug_shot_periodic_max_per_episode):
                return
            now_ts = time.time()
            if (now_ts - float(debug_periodic_shot_last_at)) < interval:
                return
            path = capture_debug_snapshot(
                page=page,
                tracker=tracker,
                rec=rec_obj,
                tag="periodic",
                out_dir=str(args.debug_shot_dir),
            )
            if path:
                debug_periodic_shot_last_at = now_ts
                debug_periodic_shot_count_episode += 1
                if args.debug_verbose:
                    print(
                        f"[dbg] periodic-snapshot count={debug_periodic_shot_count_episode}/"
                        f"{int(args.debug_shot_periodic_max_per_episode)} interval={interval:.1f}s"
                    )

        try:
            while not page.is_closed():
                now = time.time()
                cur_url = page.url or ""
                in_match_url = bool(MATCH_URL_RE.search(cur_url))
                url_mid = extract_match_id_from_url(cur_url)

                if args.max_seconds > 0 and (now - run_started_at) >= args.max_seconds:
                    print("[auto] max-seconds reached; stopping")
                    break

                # URL match boundary is the most reliable way to separate episodes.
                if url_mid != observed_url_match_id:
                    prev_url_mid = observed_url_match_id
                    prev_seen_play = seen_in_progress_this_match
                    prev_leave_sent = leave_sent_for_match_id
                    prev_leave_confirmed = leave_confirmed_for_match_id
                    prev_episode_idx = episode_index
                    prev_episode_started_at = episode_started_at
                    prev_episode_actions = episode_actions
                    prev_episode_watchdog = episode_watchdog_retries

                    if prev_url_mid is not None:
                        prev_dur = 0.0 if prev_episode_started_at is None else max(0.0, now - float(prev_episode_started_at))
                        leave_sent_ok = prev_leave_sent == prev_url_mid
                        leave_confirmed_ok = prev_leave_confirmed == prev_url_mid
                        smooth = bool(prev_seen_play and leave_sent_ok)
                        if smooth:
                            smooth_episodes += 1
                        print(
                            f"[dbg] episode-end idx={prev_episode_idx} mid={prev_url_mid} smooth={int(smooth)} "
                            f"seen_play={int(bool(prev_seen_play))} leave_sent={int(bool(leave_sent_ok))} "
                            f"leave_confirm={int(bool(leave_confirmed_ok))} actions={prev_episode_actions} "
                            f"watchdog_retries={prev_episode_watchdog} dur={prev_dur:.1f}s "
                            f"smooth_total={smooth_episodes}"
                        )
                        if int(args.debug_stop_after_smooth) > 0 and smooth_episodes >= int(args.debug_stop_after_smooth):
                            print(
                                f"[dbg] stop-after-smooth reached smooth_total={smooth_episodes} "
                                f"target={int(args.debug_stop_after_smooth)}"
                            )
                            stop_after_summary = True

                    observed_url_match_id = url_mid
                    seen_in_progress_this_match = False
                    finish_seen_at = None
                    leave_sent_for_match_id = None
                    leave_confirmed_for_match_id = None
                    leave_pending_for_match_id = None
                    leave_pending_at = 0.0
                    last_action_guard = None
                    last_guard_sent_at = 0.0
                    last_guard_action = ""
                    last_guard_retry_count = 0
                    last_state_sig = None
                    last_rec_for_debug = None
                    episode_actions = 0
                    episode_watchdog_retries = 0
                    episode_for_mid = None
                    episode_final_score_logged = False
                    episode_opponent_profile_logged = False
                    debug_shot_count_episode = 0
                    debug_shot_last_at = 0.0
                    debug_periodic_shot_count_episode = 0
                    debug_periodic_shot_last_at = 0.0

                    if not in_match_url:
                        # On lobby return, clear stale runtime state from previous match.
                        episode_started_at = None
                        reset_tracker_runtime_for_lobby(tracker)
                        if args.auto_start:
                            post_leave_hold_until = max(post_leave_hold_until, now + float(args.post_leave_pause))
                    else:
                        episode_index += 1
                        episode_for_mid = url_mid
                        episode_started_at = now
                        print(
                            f"[dbg] episode-start idx={episode_index} mid={url_mid} "
                            f"smooth_total={smooth_episodes}"
                        )
                        # On match enter, fully reset match-local tracker state.
                        prev_uid = (
                            tracker.my_user_id
                            if isinstance(tracker.my_user_id, str) and tracker.my_user_id
                            else None
                        )
                        prev_name = (
                            tracker.my_profile_name
                            if isinstance(tracker.my_profile_name, str) and tracker.my_profile_name
                            else None
                        )
                        try:
                            tracker._reset_for_new_match(url_mid)
                            if prev_uid:
                                tracker.my_user_id = prev_uid
                            if prev_name:
                                tracker.my_profile_name = prev_name
                        except Exception:
                            tracker.match_id = url_mid
                            tracker.current_turn_user_id = None
                            tracker.game_state = None
                            tracker.dice_rolls = 0
                            tracker.my_has_rolled_this_turn = False
                            tracker.inside = [str(i) for i in range(1, 6)]
                            tracker.dom_scorecard = np.full(NUM_CATEGORIES, -1, dtype=np.int32)
                            tracker.users = {}
                            tracker.my_user_id = prev_uid
                            tracker.my_profile_name = prev_name

                    print(f"[auto] match-boundary url_mid={prev_url_mid}->{url_mid}")
                    if stop_after_summary:
                        break

                # Match lifecycle guard for safe leave logic.
                cur_mid = str(tracker.match_id) if tracker.match_id is not None else None
                if cur_mid != observed_match_id:
                    observed_match_id = cur_mid
                    seen_in_progress_this_match = False
                    finish_seen_at = None
                    leave_sent_for_match_id = None
                    leave_confirmed_for_match_id = None
                    leave_pending_for_match_id = None
                    leave_pending_at = 0.0
                    last_action_guard = None
                    last_guard_sent_at = 0.0
                    last_guard_action = ""
                    last_guard_retry_count = 0

                state_s = "" if tracker.game_state is None else str(tracker.game_state)
                if in_match_url and state_s in ("IN_PROGRESS", "INTERMISSION", "SIMULATING_PHYSICS"):
                    seen_in_progress_this_match = True
                if in_match_url and state_s in ("ENDED", "FINISH", "REVEAL"):
                    if finish_seen_at is None:
                        finish_seen_at = now
                else:
                    finish_seen_at = None

                status_tick = (now - last_status_at) >= max(0.5, float(args.status_every))
                if status_tick:
                    print(
                        f"[auto] status url={page.url} state={tracker.game_state} "
                        f"my_turn={tracker.my_turn} rolls={tracker.dice_rolls} my={tracker.my_user_id}"
                    )
                    last_status_at = now

                if in_match_url and (not episode_opponent_profile_logged) and tracker.my_user_id and tracker.users:
                    try:
                        humans = 0
                        bots = 0
                        others: list[str] = []
                        for uid, node in tracker.users.items():
                            if not isinstance(uid, str) or uid == tracker.my_user_id:
                                continue
                            if not _is_probable_user_id(uid):
                                continue
                            others.append(uid)
                            if bool((node or {}).get("bot", False)):
                                bots += 1
                            else:
                                humans += 1
                        if others:
                            print(
                                f"[perf] opponents humans={int(humans)} bots={int(bots)} "
                                f"count={len(others)} mid={tracker.match_id}"
                            )
                            episode_opponent_profile_logged = True
                    except Exception:
                        pass

                if my_scorecard_filled(tracker):
                    marker = str(tracker.match_id or page.url)
                    if marker != last_filled_notified_match:
                        last_filled_notified_match = marker
                        print("[auto] my scorecard filled; waiting for next match")
                    if not episode_final_score_logged:
                        try:
                            totals = compute_totals(tracker._my_scorecard())
                            print(
                                f"[perf] my-final-score={int(totals.total)} "
                                f"upper={int(totals.upper_sum)} bonus={int(totals.bonus)} "
                                f"mid={tracker.match_id}"
                            )
                            episode_final_score_logged = True
                        except Exception:
                            pass

                if auto_start_enabled and in_match_url:
                    auto_start_enabled = False
                    print("[auto] auto-start disabled (match active)")
                # Leave only after this match has actually entered play and then ended.
                end_screen = False
                try:
                    end_screen = is_match_end_screen(page)
                except PlaywrightError:
                    end_screen = False

                can_try_leave = should_try_leave(
                    in_match_url=in_match_url,
                    url_mid=url_mid,
                    leave_sent_for_match_id=leave_sent_for_match_id,
                    seen_in_progress_this_match=seen_in_progress_this_match,
                    state_s=state_s,
                    finish_seen_at=finish_seen_at,
                    now=now,
                    leave_settle_seconds=float(args.leave_settle_seconds),
                    end_screen=end_screen,
                    post_leave_hold_until=post_leave_hold_until,
                )
                # Manual mode: never auto-leave after match end.
                if not bool(args.auto_start):
                    can_try_leave = False
                leave_pending_left = 0.0
                if (
                    url_mid is not None
                    and leave_pending_for_match_id == url_mid
                    and (now - float(leave_pending_at)) < float(args.leave_retry_seconds)
                ):
                    leave_pending_left = float(args.leave_retry_seconds) - (now - float(leave_pending_at))
                    can_try_leave = False

                if status_tick and args.debug_verbose:
                    finish_age = -1.0 if finish_seen_at is None else max(0.0, now - float(finish_seen_at))
                    hold_left = max(0.0, float(post_leave_hold_until) - now)
                    print(
                        f"[dbg] gate mid={url_mid} can_leave={int(bool(can_try_leave))} "
                        f"seen_play={int(bool(seen_in_progress_this_match))} "
                        f"end_screen={int(bool(end_screen))} finish_age={finish_age:.2f} "
                        f"hold_left={hold_left:.2f} leave_retry_left={leave_pending_left:.2f} "
                        f"auto_start={int(bool(auto_start_enabled))}"
                    )

                if can_try_leave:
                    clicked_leave = False
                    try:
                        clicked_leave = bool(
                            click_button_contains(page, KOR_MATCH_LEAVE)
                            or click_clickable_contains(page, KOR_MATCH_LEAVE)
                        )
                    except PlaywrightError:
                        clicked_leave = False

                    if clicked_leave:
                        leave_pending_for_match_id = url_mid
                        leave_pending_at = time.time()
                        last_click_at = time.time()
                        dirty = True
                        print("[auto] act=match-leave")
                        confirmed = False
                        for _ in range(12):
                            time.sleep(0.12)
                            try:
                                if click_match_leave_confirm(page):
                                    leave_sent_for_match_id = url_mid
                                    leave_confirmed_for_match_id = url_mid
                                    leave_pending_for_match_id = None
                                    leave_pending_at = 0.0
                                    print("[auto] act=confirm(match-leave)")
                                    last_click_at = time.time()
                                    confirmed = True
                                    break
                            except PlaywrightError:
                                break

                        auto_start_enabled = False
                        if confirmed:
                            post_leave_hold_until = max(
                                post_leave_hold_until,
                                time.time() + float(args.post_leave_pause),
                            )
                        else:
                            print("[warn] leave-confirm-missed; will retry")
                            maybe_snapshot("leave_confirm_missed", rec_obj=None)
                        time.sleep(0.35)
                        continue

                # Re-enable auto-start once we are back in lobby-like page.
                if (
                    args.auto_start
                    and not auto_start_enabled
                    and not in_match_url
                    and now >= post_leave_hold_until
                ):
                    auto_start_enabled = True
                    print("[auto] auto-start re-enabled")

                if auto_start_enabled and in_match_url:
                    auto_start_enabled = False
                    print("[auto] auto-start disabled (match url)")

                if auto_start_enabled and startup_deadline is not None and now >= startup_deadline:
                    if not in_match_url and tracker.match_id is None:
                        print("[auto] startup-timeout reached before entering match; stopping")
                        break

                try:
                    if (
                        auto_start_enabled
                        and now >= post_leave_hold_until
                        and (now - last_auto_start_click) >= 0.8
                        and try_auto_start(page)
                    ):
                        dirty = True
                        last_click_at = time.time()
                        last_auto_start_click = time.time()
                        print(f"[auto] act=auto-start url={page.url}")
                except PlaywrightError:
                    time.sleep(0.1)
                    continue

                # Handle zero-score warning modal first.
                try:
                    if click_zero_score_confirm(page):
                        last_click_at = time.time()
                        last_action_guard = None
                        dirty = True
                        print("[auto] act=?뺤씤(0??寃쎄퀬)")
                        time.sleep(0.2)
                        continue
                except PlaywrightError:
                    time.sleep(0.1)
                    continue

                dom_hint = read_dom_hint(page)
                dom_hint_error = dom_hint.get("_error") if isinstance(dom_hint, dict) else None
                if isinstance(dom_hint_error, str) and dom_hint_error:
                    if args.debug_verbose and (now - last_dom_hint_error_at) >= 3.0:
                        print(f"[warn] dom-hint-read-failed: {dom_hint_error}")
                        last_dom_hint_error_at = now
                if tracker.apply_dom_hint(dom_hint):
                    dirty = True
                # Optional periodic snapshot for timeline debugging.
                maybe_periodic_snapshot(rec_obj=last_rec_for_debug)

                roll_text = str(dom_hint.get("roll_text") or "")
                roll_text_l = roll_text.lower()
                dom_turn_name = str(dom_hint.get("turn_name") or "")
                my_name = str(tracker.my_profile_name or "")
                dom_turn_match = bool(dom_turn_name and my_name and "".join(dom_turn_name.lower().split()) == "".join(my_name.lower().split()))
                dom_roll_visible = bool(dom_hint.get("roll_visible"))
                dom_roll_enabled = bool(dom_hint.get("roll_enabled"))
                dom_no_rolls_left = ("남은 횟수 없음" in roll_text) or ("no rolls left" in roll_text_l)
                dom_reroll_phase = ("다시" in roll_text) or ("마지막" in roll_text) or ("reroll" in roll_text_l) or ("last roll" in roll_text_l)
                dom_turn_like = bool(dom_turn_match or (dom_roll_visible and (dom_roll_enabled or dom_no_rolls_left or dom_reroll_phase)))

                # Fallback bootstrap: if roll button is available but state tracking is lagging,
                # click first roll once so game does not stall in "can't start rolling" state.
                state_s = "" if tracker.game_state is None else str(tracker.game_state)
                if (
                    bool(dom_hint.get("roll_visible"))
                    and bool(dom_hint.get("roll_enabled"))
                    and not bool(dom_hint.get("rolling"))
                    and in_match_url
                    and int(tracker.dice_rolls) <= 0
                    and (now - last_click_at) >= args.click_cooldown
                    and state_s in ("", "WAITING", "STARTING", "IN_PROGRESS", "INTERMISSION", "SIMULATING_PHYSICS")
                ):
                    try:
                        if click_roll_button(page):
                            last_click_at = time.time()
                            last_action_guard = None
                            dirty = True
                            print("[auto] act=援대━湲?(fallback bootstrap)")
                    except PlaywrightError:
                        pass

                if not dirty and (now - last_click_at) > args.poll_interval:
                    dirty = True

                if dirty:
                    dirty = False
                    rec = None
                    if in_match_url and str(tracker.game_state) in (
                        "WAITING",
                        "STARTING",
                        "IN_PROGRESS",
                        "INTERMISSION",
                        "SIMULATING_PHYSICS",
                    ):
                        rec = tracker.recommend_dp(planner)
                    last_rec_for_debug = rec if isinstance(rec, dict) else None
                    sig = tracker.state_signature() + "|" + json.dumps(rec, ensure_ascii=False, sort_keys=True)
                    if sig != last_state_sig:
                        last_state_sig = sig
                        if rec is None:
                            print(
                                f"[auto] wait turn={tracker.current_turn_user_id} "
                                f"my={tracker.my_user_id} state={tracker.game_state} rolls={tracker.dice_rolls}"
                            )
                        elif rec.get("action_type") == "select":
                            print(
                                f"[auto] rec=湲곕줉 category={rec.get('category_ko')} "
                                f"score={rec.get('predicted_score_now')} rolls={tracker.dice_rolls}"
                            )
                        else:
                            print(f"[auto] rec=由щ· keep={rec.get('keep_values', [])} rolls={tracker.dice_rolls}")

                    # If action looked successful but state did not move, retry same state after timeout.
                    if last_action_guard is not None:
                        current_guard_now = tracker.state_signature()
                        if current_guard_now != last_action_guard:
                            last_guard_retry_count = 0
                            last_guard_sent_at = 0.0
                            last_guard_action = ""
                        elif (now - float(last_guard_sent_at)) >= float(args.action_retry_seconds):
                            last_guard_retry_count += 1
                            episode_watchdog_retries += 1
                            print(
                                f"[warn] action-stall mid={url_mid} action={last_guard_action} "
                                f"retry={last_guard_retry_count}/{int(args.action_max_retries)} "
                                f"state={tracker.game_state} rolls={tracker.dice_rolls}"
                            )
                            if "select" in str(last_guard_action):
                                maybe_snapshot("action_stall_select", rec)
                                if (not bool(args.no_select_ws_on_stall)) and isinstance(rec, dict) and rec.get("action_type") == "select":
                                    try:
                                        cidx_ws = int(rec.get("category_index", -1))
                                    except Exception:
                                        cidx_ws = -1
                                    if cidx_ws >= 0:
                                        try:
                                            ws_stall = send_selection_action(
                                                page=page,
                                                category_index=cidx_ws,
                                                score_now=int(rec.get("predicted_score_now", 0)),
                                                scorecard=tracker._my_scorecard(),
                                                user_id=tracker.my_user_id,
                                            )
                                        except PlaywrightError:
                                            ws_stall = False
                                        if ws_stall:
                                            print(
                                                f"[auto] act=select(ws-stall) idx={cidx_ws} "
                                                f"key={CATEGORY_INDEX_TO_WS_KEY.get(cidx_ws)}"
                                            )
                                            last_click_at = time.time()
                            # Re-open guard so action can be attempted again.
                            last_action_guard = None
                            last_guard_sent_at = now
                            if last_guard_retry_count > int(args.action_max_retries):
                                # Hard reset retry counter after excessive repeats to avoid lock-in.
                                last_guard_retry_count = 0

                    can_action_phase = bool(
                        rec is not None
                        and in_match_url
                        and (tracker.my_turn or dom_turn_like)
                        and str(tracker.game_state) in ("IN_PROGRESS", "INTERMISSION", "SIMULATING_PHYSICS")
                        and not bool(dom_hint.get("rolling", False))
                        and (now - last_click_at) >= args.click_cooldown
                    )
                    if status_tick and args.debug_verbose and rec is not None:
                        action_guard_state = tracker.state_signature()
                        print(
                            f"[dbg] action-gate can_act={int(bool(can_action_phase))} "
                            f"in_match={int(bool(in_match_url))} my_turn={int(bool(tracker.my_turn))} "
                            f"dom_turn_like={int(bool(dom_turn_like))} "
                            f"state={tracker.game_state} rolling={int(bool(dom_hint.get('rolling', False)))} "
                            f"cooldown_ok={int(bool((now - last_click_at) >= args.click_cooldown))} "
                            f"guard_eq={int(bool(last_action_guard is not None and action_guard_state == last_action_guard))}"
                        )

                    # action phase
                    if can_action_phase:
                        guard = tracker.state_signature()
                        if guard != last_action_guard:
                            acted = False
                            action_desc = ""

                            if rec.get("action_type") == "roll":
                                first_roll_required = bool(rec.get("first_roll_required", False))
                                reroll_indices = [int(x) for x in rec.get("reroll_indices", [])]
                                ws_sent = False
                                if reroll_indices:
                                    if not first_roll_required:
                                        try:
                                            moved = humanize_inside_transition(
                                                page=page,
                                                current_inside=list(tracker.inside),
                                                target_inside=reroll_indices,
                                                user_id=tracker.my_user_id,
                                                step_min=float(args.human_step_min),
                                                step_max=float(args.human_step_max),
                                                hesitate_prob=float(args.human_hesitate_prob),
                                                hesitate_extra_min=float(args.human_hesitate_extra_min),
                                                hesitate_extra_max=float(args.human_hesitate_extra_max),
                                            )
                                        except PlaywrightError:
                                            moved = False
                                        if moved:
                                            tracker.inside = [str(x) for x in _normalize_inside_indices(reroll_indices)]
                                            print(f"[auto] act=inside(human) reroll={reroll_indices}")
                                            human_sleep(
                                                args.human_pre_roll_min,
                                                args.human_pre_roll_max,
                                                args.human_hesitate_prob,
                                                args.human_hesitate_extra_min,
                                                args.human_hesitate_extra_max,
                                            )
                                    try:
                                        ws_sent = send_roll_action(page, reroll_indices, tracker.my_user_id)
                                    except PlaywrightError:
                                        ws_sent = False
                                if ws_sent:
                                    acted = True
                                    action_desc = "roll(ws)"
                                    print(f"[auto] act=roll(ws) reroll={reroll_indices}")
                                else:
                                    # Fallback to legacy path: update inside then click roll.
                                    if not first_roll_required and reroll_indices:
                                        try:
                                            sent_inside = send_inside_selection(page, reroll_indices, tracker.my_user_id)
                                        except PlaywrightError:
                                            sent_inside = False
                                        if sent_inside:
                                            print(f"[auto] act=inside reroll={reroll_indices}")
                                            time.sleep(0.10)
                                        else:
                                            print("[auto] warn=inside-send-failed; fallback=roll-click")
                                    try:
                                        acted = click_roll_button(page)
                                    except PlaywrightError:
                                        acted = False
                                    action_desc = "roll"
                            elif rec.get("action_type") == "select":
                                cidx = int(rec.get("category_index", -1))
                                if cidx >= 0:
                                    try:
                                        current_scorecard = tracker._my_scorecard()
                                        already_used = int(current_scorecard[cidx]) >= 0
                                    except Exception:
                                        current_scorecard = tracker._my_scorecard()
                                        already_used = False

                                    if already_used:
                                        used_val = int(current_scorecard[cidx])
                                        mark_category_locally_used(tracker, cidx, used_val)
                                        dirty = True
                                        last_action_guard = None
                                        print(
                                            f"[auto] skip=already-used idx={cidx} "
                                            f"key={CATEGORY_INDEX_TO_WS_KEY.get(cidx)} value={used_val}"
                                        )
                                        continue

                                    dom_selected = False
                                    try:
                                        dom_selected = click_category_cell(page, cidx)
                                    except PlaywrightError:
                                        dom_selected = False

                                    if dom_selected:
                                        acted = True
                                        action_desc = "select(dom)"
                                    elif bool(args.select_ws_fallback):
                                        ws_selected = False
                                        try:
                                            ws_selected = send_selection_action(
                                                page=page,
                                                category_index=cidx,
                                                score_now=int(rec.get("predicted_score_now", 0)),
                                                scorecard=tracker._my_scorecard(),
                                                user_id=tracker.my_user_id,
                                            )
                                        except PlaywrightError:
                                            ws_selected = False

                                        if ws_selected:
                                            acted = True
                                            action_desc = "select(ws)"
                                        else:
                                            action_desc = "select(dom+ws-failed)"
                                    else:
                                        action_desc = "select(dom-failed)"

                                    if acted and action_desc == "select(ws)":
                                        print(
                                            f"[auto] act=select(ws) idx={cidx} "
                                            f"key={CATEGORY_INDEX_TO_WS_KEY.get(cidx)}"
                                        )

                            if acted:
                                last_click_at = time.time()
                                last_action_guard = guard
                                last_guard_sent_at = time.time()
                                last_guard_action = action_desc
                                last_guard_retry_count = 0
                                episode_actions += 1
                                print(f"[auto] act={format_action(action_desc, rec)}")

                                if rec.get("action_type") == "select" and int(rec.get("predicted_score_now", -1)) == 0:
                                    for _ in range(6):
                                        time.sleep(0.15)
                                        try:
                                            confirmed = click_zero_score_confirm(page)
                                        except PlaywrightError:
                                            confirmed = False
                                        if confirmed:
                                            last_click_at = time.time()
                                            print("[auto] act=?뺤씤(0??寃쎄퀬)")
                                            break
                            else:
                                if status_tick and args.debug_verbose:
                                    if rec.get("action_type") == "select":
                                        print(
                                            f"[warn] action-click-failed type={rec.get('action_type')} "
                                            f"category={rec.get('category_key')} rolls={tracker.dice_rolls} "
                                            f"detail={json.dumps(get_last_category_click_debug(), ensure_ascii=False)}"
                                        )
                                    else:
                                        print(
                                            f"[warn] action-click-failed type={rec.get('action_type')} "
                                            f"category={rec.get('category_key')} rolls={tracker.dice_rolls}"
                                        )
                                if rec.get("action_type") == "select":
                                    maybe_snapshot("action_click_failed_select", rec)
                                    try:
                                        cidx_sync = int(rec.get("category_index", -1))
                                    except Exception:
                                        cidx_sync = -1
                                    click_debug = get_last_category_click_debug()
                                    hit_obj = click_debug.get("hit") if isinstance(click_debug, dict) else None
                                    reason = str(hit_obj.get("reason", "")) if isinstance(hit_obj, dict) else ""
                                    if cidx_sync >= 0 and reason == "row-found-no-open-self-cell":
                                        used_val = hit_obj.get("usedValue") if isinstance(hit_obj, dict) else None
                                        if mark_category_locally_used(tracker, cidx_sync, used_val):
                                            ws_key = CATEGORY_INDEX_TO_WS_KEY.get(cidx_sync)
                                            try:
                                                used_log = 0 if used_val is None else max(0, int(used_val))
                                            except Exception:
                                                used_log = 0
                                            dirty = True
                                            print(
                                                f"[auto] sync=scorecard-used idx={cidx_sync} "
                                                f"key={ws_key} value={used_log}"
                                            )
                                if (now - last_click_at) >= max(args.click_cooldown, 0.8):
                                    last_action_guard = None

                time.sleep(args.poll_interval)
        except KeyboardInterrupt:
            print("[auto] stopping...")
        except Exception as e:
            print(f"[auto] error: {type(e).__name__}: {e}")
            raise

        if bool(getattr(args, "exact_save_cache_on_exit", True)) and isinstance(planner, ArrayLazyYachtPolicy):
            saved = bool(planner.save_persistent_cache(path=cache_path))
            stats = planner.cache_stats()
            print(
                f"[auto] exact cache save={int(bool(saved))} path={cache_path} "
                f"future={int(getattr(stats, 'future_cached_states', 0))} "
                f"roll={int(getattr(stats, 'roll_cached_states', 0))}"
            )

        browser.close()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto player for bloob.io Yacht using exact DP policy")
    parser.add_argument("--url", default="https://bloob.io/ko/yacht")
    parser.add_argument(
        "--auto-start",
        dest="auto_start",
        action="store_true",
        default=True,
        help="Auto click guest/random/start buttons (default: on)",
    )
    parser.add_argument(
        "--no-auto-start",
        dest="auto_start",
        action="store_false",
        help="Disable auto-start flow",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--channel", default="chrome", help="Browser channel (chrome/chromium/msedge) or 'none'")
    parser.add_argument("--poll-interval", type=float, default=0.1)
    parser.add_argument("--click-cooldown", type=float, default=0.25)
    parser.add_argument("--policy", choices=["exact"], default="exact")
    parser.add_argument(
        "--exact-cache-path",
        default="artifacts/lazy_cache_full13_seeded.npz",
        help="Persistent npz cache path for --policy exact",
    )
    parser.add_argument(
        "--exact-no-cache-load",
        action="store_true",
        help="Disable loading exact npz cache on startup",
    )
    parser.add_argument(
        "--exact-save-cache-on-exit",
        dest="exact_save_cache_on_exit",
        action="store_true",
        default=True,
        help="Save exact npz cache on exit (default: on)",
    )
    parser.add_argument(
        "--no-exact-save-cache-on-exit",
        dest="exact_save_cache_on_exit",
        action="store_false",
        help="Disable exact cache save on exit",
    )
    # Compatibility options kept intentionally as no-op for older commands.
    parser.add_argument("--exact-prime-seed", type=int, default=20260304, help="deprecated compatibility flag")
    parser.add_argument("--exact-prime-on-start", action="store_true", default=True, help="deprecated compatibility flag")
    parser.add_argument("--no-exact-prime-on-start", dest="exact_prime_on_start", action="store_false", help="deprecated compatibility flag")
    parser.add_argument("--exact-prime-timeout", type=float, default=0.0, help="deprecated compatibility flag")
    parser.add_argument("--target-nickname", default="", help="deprecated compatibility flag")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="Stop after N seconds (0: no limit)")
    parser.add_argument(
        "--stop-on-my-card",
        action="store_true",
        help="Deprecated: no longer exits; kept for compatibility",
    )
    parser.add_argument("--startup-timeout", type=float, default=0.0, help="Abort if auto-start cannot enter match in N sec (0: wait indefinitely)")
    parser.add_argument("--status-every", type=float, default=3.0, help="Status log interval in seconds")
    parser.add_argument("--leave-settle-seconds", type=float, default=1.0, help="Wait this long on end screen before clicking leave")
    parser.add_argument("--leave-retry-seconds", type=float, default=2.0, help="Retry leave click after this cooldown if confirm was missed")
    parser.add_argument("--post-leave-pause", type=float, default=1.2, help="Hold auto-start for a short pause after leave")
    parser.add_argument("--action-retry-seconds", type=float, default=2.5, help="Retry an action if state guard did not change in N sec")
    parser.add_argument("--action-max-retries", type=int, default=4, help="Max repeated watchdog retries per guard window")
    parser.add_argument("--debug-verbose", action="store_true", help="Print extra gate diagnostics")
    parser.add_argument("--debug-stop-after-smooth", type=int, default=0, help="Stop automatically after N smooth episodes")
    parser.add_argument("--debug-shot-on-fail", action="store_true", help="Capture screenshot+DOM snapshot on key action failures")
    parser.add_argument("--debug-shot-dir", default="artifacts/debug_shots", help="Directory for debug screenshots")
    parser.add_argument("--debug-shot-cooldown", type=float, default=4.0, help="Minimum seconds between debug snapshots")
    parser.add_argument("--debug-shot-max-per-episode", type=int, default=6, help="Max debug snapshots per episode")
    parser.add_argument(
        "--debug-shot-interval",
        type=float,
        default=0.0,
        help="Capture periodic screenshot+DOM snapshot every N seconds (0: off)",
    )
    parser.add_argument(
        "--debug-shot-periodic-max-per-episode",
        type=int,
        default=120,
        help="Max periodic debug snapshots per episode",
    )
    parser.add_argument("--human-step-min", type=float, default=0.0, help="Min delay for one-by-one keep/unkeep step")
    parser.add_argument("--human-step-max", type=float, default=0.0, help="Max delay for one-by-one keep/unkeep step")
    parser.add_argument("--human-pre-roll-min", type=float, default=0.0, help="Min delay between last keep step and roll")
    parser.add_argument("--human-pre-roll-max", type=float, default=0.0, help="Max delay between last keep step and roll")
    parser.add_argument("--human-hesitate-prob", type=float, default=0.0, help="Chance of extra hesitation delay")
    parser.add_argument("--human-hesitate-extra-min", type=float, default=0.0, help="Extra hesitation min delay")
    parser.add_argument("--human-hesitate-extra-max", type=float, default=0.0, help="Extra hesitation max delay")
    parser.add_argument(
        "--select-ws-fallback",
        action="store_true",
        help="Fallback to websocket SELECTION when DOM cell click fails (off by default for stability)",
    )
    parser.add_argument(
        "--no-select-ws-on-stall",
        action="store_true",
        help="Disable websocket SELECTION fallback on select(dom) stall",
    )
    parser.add_argument("--select-ws-primary", action="store_true", help="deprecated compatibility flag")
    parser.add_argument("--select-settle-seconds", type=float, default=1.0, help="deprecated compatibility flag")
    return parser.parse_args()


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

