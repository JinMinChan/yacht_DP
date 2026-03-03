from __future__ import annotations

import json
import os
import random
import re
import time
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np

from core.live_tracker import CATEGORY_KEY_TO_INDEX, LiveYachtTracker
from core.yacht_core import NUM_CATEGORIES, compute_totals
KOR_GUEST_PLAY = "\uac8c\uc2a4\ud2b8\ub85c \ud50c\ub808\uc774"
KOR_RANDOM_MATCH = "\ubb34\uc791\uc704 \uc0c1\ub300\uc640 \ub300\uacb0"
KOR_MATCH_START = "\ub9e4\uce58 \uc2dc\uc791"
KOR_CONFIRM = "\ud655\uc778"
KOR_CANCEL = "\ucde8\uc18c"
KOR_ZERO_SCORE_WARNING_1 = "\uc815\ub9d0\uc778\uac00\uc694"
KOR_ZERO_SCORE_WARNING_2 = "\uc810\uc218\ub97c \uc5bb\uc744 \uc218 \uc5c6\uc5b4\uc694"
KOR_ROLLING = "\uad74\ub9ac\ub294 \uc911"
KOR_MATCH_LEAVE = "\ub9e4\uce58 \ub098\uac00\uae30"
KOR_MATCH_END = "\ub9e4\uce58 \uc885\ub8cc"
MATCH_URL_RE = re.compile(r"/yacht/\d+")
MATCH_URL_ID_RE = re.compile(r"/yacht/(\d+)")

CATEGORY_LABEL_CANDIDATES: Dict[int, list[str]] = {
    0: ["\uc5d0\uc774\uc2a4", "ones", "one"],
    1: ["\ub4c0\uc5bc", "twos", "two"],
    2: ["\ud2b8\ub9ac\ud50c", "threes", "three"],
    3: ["\ucffc\ub4dc", "fours", "four"],
    4: ["\ud39c\ud0c0", "fives", "five"],
    5: ["\ud5e5\uc0ac", "sixes", "six"],
    6: ["\uc4f0\ub9ac \uc624\ube0c \uc5b4 \uce74\uc778\ub4dc", "three of a kind", "threeofakind", "three_of_a_kind"],
    7: ["\ud3ec \uc624\ube0c \uc5b4 \uce74\uc778\ub4dc", "four of a kind", "fourofakind", "four_of_a_kind"],
    8: ["\ud480\ud558\uc6b0\uc2a4", "full house", "fullhouse"],
    9: ["\uc2a4\ubab0 \uc2a4\ud2b8\ub808\uc774\ud2b8", "small straight", "smallstraight", "small_straight"],
    10: ["\ub77c\uc9c0 \uc2a4\ud2b8\ub808\uc774\ud2b8", "large straight", "largestraight", "large_straight"],
    11: ["\uc694\ud2b8", "yacht"],
    12: ["\ucc2c\uc2a4", "chance"],
}
CATEGORY_LABEL_CANDIDATES_JS: Dict[str, list[str]] = {
    str(int(k)): list(v) for k, v in CATEGORY_LABEL_CANDIDATES.items()
}

CATEGORY_INDEX_TO_WS_KEY: Dict[int, str] = {int(v): str(k) for k, v in CATEGORY_KEY_TO_INDEX.items()}
LAST_CATEGORY_CLICK_DEBUG: Dict[str, Any] = {}


def extract_match_id_from_url(url: Optional[str]) -> Optional[str]:
    if not isinstance(url, str) or not url:
        return None
    m = MATCH_URL_ID_RE.search(url)
    return m.group(1) if m else None


def reset_tracker_runtime_for_lobby(tracker: LiveYachtTracker) -> None:
    """
    Clear transient in-match state when we are back in lobby.
    Match state must be fully isolated to avoid cross-match scorecard leakage.
    """
    prev_uid = tracker.my_user_id if isinstance(tracker.my_user_id, str) and tracker.my_user_id else None
    prev_name = (
        tracker.my_profile_name if isinstance(tracker.my_profile_name, str) and tracker.my_profile_name else None
    )
    try:
        tracker._reset_for_new_match(None)
        # Keep stable local identity to avoid turn-detection stalls just after lobby->match transitions.
        if prev_uid:
            tracker.my_user_id = prev_uid
        if prev_name:
            tracker.my_profile_name = prev_name
        return
    except Exception:
        pass
    tracker.match_id = None
    tracker.current_turn_user_id = None
    tracker.game_state = None
    tracker.dice_rolls = 0
    tracker.my_has_rolled_this_turn = False
    tracker.inside = [str(i) for i in range(1, 6)]
    tracker.dom_scorecard = np.full(NUM_CATEGORIES, -1, dtype=np.int32)
    tracker.users = {}
    tracker.my_user_id = prev_uid
    tracker.my_profile_name = prev_name


def should_try_leave(
    in_match_url: bool,
    url_mid: Optional[str],
    leave_sent_for_match_id: Optional[str],
    seen_in_progress_this_match: bool,
    state_s: str,
    finish_seen_at: Optional[float],
    now: float,
    leave_settle_seconds: float,
    end_screen: bool,
    post_leave_hold_until: float,
) -> bool:
    if not in_match_url:
        return False
    if not url_mid:
        return False
    if leave_sent_for_match_id == url_mid:
        return False
    if not seen_in_progress_this_match:
        return False
    if state_s not in ("ENDED", "FINISH", "REVEAL"):
        return False
    if finish_seen_at is None:
        return False
    if (now - float(finish_seen_at)) < float(leave_settle_seconds):
        return False
    if not end_screen:
        return False
    if now < float(post_leave_hold_until):
        return False
    return True


def install_socket_sender(page) -> None:
    """
    Inject a small hook so Python can send socket.io frames from page context.
    """
    page.add_init_script(
        """
        if (!window.__yachtWsHookInstalled) {
          window.__yachtWsHookInstalled = true;
          window.__yachtSockets = [];

          const OriginalWebSocket = window.WebSocket;
          const register = (ws) => {
            try {
              window.__yachtSockets.push(ws);
              ws.addEventListener('close', () => {
                window.__yachtSockets = window.__yachtSockets.filter((x) => x !== ws);
              });
            } catch (_) {}
          };

          function WrappedWebSocket(url, protocols) {
            const ws = (protocols === undefined)
              ? new OriginalWebSocket(url)
              : new OriginalWebSocket(url, protocols);
            register(ws);
            return ws;
          }

          WrappedWebSocket.prototype = OriginalWebSocket.prototype;
          try { Object.setPrototypeOf(WrappedWebSocket, OriginalWebSocket); } catch (_) {}
          try { WrappedWebSocket.CONNECTING = OriginalWebSocket.CONNECTING; } catch (_) {}
          try { WrappedWebSocket.OPEN = OriginalWebSocket.OPEN; } catch (_) {}
          try { WrappedWebSocket.CLOSING = OriginalWebSocket.CLOSING; } catch (_) {}
          try { WrappedWebSocket.CLOSED = OriginalWebSocket.CLOSED; } catch (_) {}
          window.WebSocket = WrappedWebSocket;

          window.__send_socketio = (payload) => {
            const msg = String(payload || '');
            if (!msg) return false;
            const sockets = Array.isArray(window.__yachtSockets) ? window.__yachtSockets.slice().reverse() : [];
            for (const ws of sockets) {
              try {
                const url = String(ws && ws.url ? ws.url : '');
                if (!url.includes('socket.io')) continue;
                if (ws.readyState !== 1) continue;
                ws.send(msg);
                return true;
              } catch (_) {}
            }
            return false;
          };
        }
        """
    )


def my_scorecard_filled(tracker: LiveYachtTracker) -> bool:
    arr = tracker._my_scorecard()
    if not isinstance(arr, np.ndarray) or arr.shape[0] != NUM_CATEGORIES:
        return False
    return bool(np.all(arr >= 0))


def click_roll_button(page) -> bool:
    return bool(
        page.evaluate(
            """() => {
              const b = document.querySelector('.dice-turn-wrapper button');
              if (!b) return false;
              const r = b.getBoundingClientRect();
              const s = window.getComputedStyle(b);
              const visible = r.width > 0 && r.height > 0 && s.display !== 'none' && s.visibility !== 'hidden';
              if (!visible || b.disabled) return false;
              b.click();
              return true;
            }"""
        )
    )


def send_inside_selection(page, reroll_indices: list[int], user_id: Optional[str] = None) -> bool:
    indices = [str(int(x)) for x in reroll_indices if 1 <= int(x) <= 5]
    return bool(
        page.evaluate(
            """(payload) => {
              const inside = payload.inside || [];
              const userId = payload.userId || null;
              if (!Array.isArray(inside)) return false;
              if (typeof window.__send_socketio !== 'function') return false;
              const data = userId ? { id: String(userId), inside } : { inside };
              const msg = `42["game_action",{"type":"INSIDE","data":${JSON.stringify(data)}}]`;
              return !!window.__send_socketio(msg);
            }""",
            {"inside": indices, "userId": user_id},
        )
    )


def send_roll_action(page, reroll_indices: list[int], user_id: Optional[str] = None) -> bool:
    indices = [str(int(x)) for x in reroll_indices if 1 <= int(x) <= 5]
    if not indices:
        return False
    angle = random.uniform(0.0, 6.28)
    angle_offset = random.uniform(0.0, 6.28)
    return bool(
        page.evaluate(
            """(payload) => {
              const inside = payload.inside || [];
              const userId = payload.userId || null;
              const angle = Number(payload.angle || 0);
              const angleOffset = Number(payload.angleOffset || 0);
              if (!Array.isArray(inside) || inside.length <= 0) return false;
              if (typeof window.__send_socketio !== 'function') return false;

              const data = userId
                ? { id: String(userId), angle, angleOffset, inside }
                : { angle, angleOffset, inside };
              const msg = `42["game_action",{"type":"ROLL","data":${JSON.stringify(data)}}]`;
              return !!window.__send_socketio(msg);
            }""",
            {"inside": indices, "userId": user_id, "angle": angle, "angleOffset": angle_offset},
        )
    )


def _build_selection_patch(
    category_index: int,
    score_now: int,
    scorecard: np.ndarray,
) -> Dict[str, Any]:
    ws_key = CATEGORY_INDEX_TO_WS_KEY.get(int(category_index))
    if ws_key is None:
        return {}

    next_card = np.array(scorecard, dtype=np.int32).copy()
    next_card[int(category_index)] = int(score_now)
    totals = compute_totals(next_card)

    lower_vals = next_card[6:]
    lower_sum = int(np.sum(lower_vals[lower_vals >= 0])) if lower_vals.size > 0 else 0

    patch: Dict[str, Any] = {
        ws_key: int(score_now),
        f"{ws_key}_claim": [],
        "upperSum": int(totals.upper_sum),
        "upperBonus": int(totals.bonus) if int(totals.bonus) > 0 else None,
        "lowerSum": int(lower_sum),
        "total": int(totals.total),
    }
    return patch


def send_selection_action(
    page,
    category_index: int,
    score_now: int,
    scorecard: np.ndarray,
    user_id: Optional[str] = None,
) -> bool:
    ws_key = CATEGORY_INDEX_TO_WS_KEY.get(int(category_index))
    if ws_key is None:
        return False
    patch = _build_selection_patch(int(category_index), int(score_now), scorecard)
    if not patch:
        return False

    payload_data: Dict[str, Any] = {
        "type": ws_key,
        "data": patch,
    }
    if user_id:
        payload_data["userId"] = str(user_id)
        payload_data["id"] = str(user_id)

    return bool(
        page.evaluate(
            """(payload) => {
              if (typeof window.__send_socketio !== 'function') return false;
              const data = payload.data || {};
              const msg = `42["game_action",{"type":"SELECTION","data":${JSON.stringify(data)}}]`;
              return !!window.__send_socketio(msg);
            }""",
            {"data": payload_data},
        )
    )


def _normalize_inside_indices(values: list[Any]) -> list[int]:
    out = []
    for v in values:
        try:
            x = int(v)
        except Exception:
            continue
        if 1 <= x <= 5:
            out.append(x)
    return sorted(set(out))


def human_sleep(
    base_min: float,
    base_max: float,
    hesitate_prob: float,
    hesitate_extra_min: float,
    hesitate_extra_max: float,
) -> None:
    lo = max(0.0, float(base_min))
    hi = max(lo, float(base_max))
    delay = random.uniform(lo, hi)
    if random.random() < max(0.0, min(1.0, float(hesitate_prob))):
        ex_lo = max(0.0, float(hesitate_extra_min))
        ex_hi = max(ex_lo, float(hesitate_extra_max))
        delay += random.uniform(ex_lo, ex_hi)
    time.sleep(delay)


def humanize_inside_transition(
    page,
    current_inside: list[Any],
    target_inside: list[int],
    user_id: Optional[str],
    step_min: float,
    step_max: float,
    hesitate_prob: float,
    hesitate_extra_min: float,
    hesitate_extra_max: float,
) -> bool:
    """
    Change inside selection one die at a time to look human:
    - keep step: remove from reroll list
    - unkeep step: add into reroll list
    """
    cur = set(_normalize_inside_indices(current_inside))
    tgt = set(_normalize_inside_indices(target_inside))

    # keep first (remove from reroll set)
    for idx in sorted(cur - tgt):
        cur.remove(idx)
        if not send_inside_selection(page, sorted(cur), user_id):
            return False
        human_sleep(step_min, step_max, hesitate_prob, hesitate_extra_min, hesitate_extra_max)

    # unkeep next (add to reroll set)
    for idx in sorted(tgt - cur):
        cur.add(idx)
        if not send_inside_selection(page, sorted(cur), user_id):
            return False
        human_sleep(step_min, step_max, hesitate_prob, hesitate_extra_min, hesitate_extra_max)

    return True


def click_button_contains(page, needle: str) -> bool:
    return bool(
        page.evaluate(
            """(needle) => {
              const normalize = (x) => String(x || '').replace(/\\s+/g, ' ').trim();
              for (const b of Array.from(document.querySelectorAll('button'))) {
                const txt = normalize(b.textContent || '');
                if (!txt || !txt.includes(needle)) continue;
                const r = b.getBoundingClientRect();
                const s = window.getComputedStyle(b);
                const visible = r.width > 0 && r.height > 0 && s.display !== 'none' && s.visibility !== 'hidden';
                if (!visible || b.disabled) continue;
                b.click();
                return true;
              }
              return false;
            }""",
            needle,
        )
    )


def click_clickable_contains(page, needle: str) -> bool:
    return bool(
        page.evaluate(
            """(needle) => {
              const normalize = (x) => String(x || '').replace(/\\s+/g, ' ').trim();
              const sels = 'button, [role="button"], a, .input-submit, .btn, .button';
              for (const el of Array.from(document.querySelectorAll(sels))) {
                const txt = normalize(el.textContent || '');
                if (!txt || !txt.includes(needle)) continue;
                const r = el.getBoundingClientRect();
                const s = window.getComputedStyle(el);
                const visible = r.width > 0 && r.height > 0 && s.display !== 'none' && s.visibility !== 'hidden';
                if (!visible) continue;
                if ('disabled' in el && el.disabled) continue;
                el.click();
                return true;
              }
              return false;
            }""",
            needle,
        )
    )


def click_anchor_href_contains(page, needle: str) -> bool:
    return bool(
        page.evaluate(
            """(needle) => {
              const anchors = Array.from(document.querySelectorAll('a[href]'));
              for (const a of anchors) {
                const href = String(a.getAttribute('href') || '');
                if (!href.includes(needle)) continue;
                const r = a.getBoundingClientRect();
                const s = window.getComputedStyle(a);
                const visible = r.width > 0 && r.height > 0 && s.display !== 'none' && s.visibility !== 'hidden';
                if (!visible) continue;
                a.click();
                return true;
              }
              return false;
            }""",
            needle,
        )
    )


def click_button_by_class(page, class_selector: str) -> bool:
    try:
        loc = page.locator(class_selector)
        if loc.count() <= 0:
            return False
        for i in range(loc.count()):
            btn = loc.nth(i)
            if not btn.is_visible():
                continue
            if btn.is_disabled():
                continue
            btn.click(timeout=1000)
            return True
        return False
    except Exception:
        return False


def click_category_cell(page, category_index: int) -> bool:
    """
    Click target category in self score column with a trusted pointer click.
    Label-based row match is primary because score-row order can drift.
    """
    global LAST_CATEGORY_CLICK_DEBUG
    LAST_CATEGORY_CLICK_DEBUG = {"category_index": int(category_index)}
    try:
        hit = page.evaluate(
            """(payload) => {
          const idx = Number(payload.categoryIndex);
          const labelMap = payload.labelMap || {};
          const rowIndexFallbackMap = {
            0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6,
            6: 11, 7: 12, 8: 13, 9: 14, 10: 15, 11: 16, 12: 17
          };
          const normalize = (x) => String(x || '').toLowerCase().replace(/\\s+/g, ' ').trim();
          const parseIntFromText = (x) => {
            const m = String(x || '').match(/-?\\d+/);
            return m ? parseInt(m[0], 10) : null;
          };
          const isVisible = (el) => {
            if (!el) return false;
            const rc = el.getBoundingClientRect();
            if (rc.width <= 0 || rc.height <= 0) return false;
            const sc = window.getComputedStyle(el);
            return sc.display !== 'none' && sc.visibility !== 'hidden';
          };
          const compact = (x) => normalize(x).replace(/[^a-z0-9가-힣]/g, '');
          const findCategoryIndex = (rowLabel) => {
            const rowCompact = compact(rowLabel);
            for (const [k, cands] of Object.entries(labelMap)) {
              const cidx = Number(k);
              if (!Number.isInteger(cidx)) continue;
              if (!Array.isArray(cands)) continue;
              for (const cand of cands) {
                const c = normalize(String(cand || ''));
                if (!c) continue;
                if (
                  rowLabel === c ||
                  rowLabel.startsWith(c + ' ') ||
                  rowCompact === compact(c)
                ) {
                  return cidx;
                }
              }
            }
            return null;
          };
          const findSelfColumnIndex = (table) => {
            const rows = Array.from(table.querySelectorAll('tr'));
            for (const row of rows) {
              const cells = Array.from(row.querySelectorAll('th, td'));
              for (let i = 0; i < cells.length; i += 1) {
                const cls = String(cells[i].className || '');
                if (cls.includes('column-self')) return i;
              }
            }
            return -1;
          };
          const pickSelfCell = (row, selfColIdx) => {
            // Primary: explicit self column class.
            const selfCells = Array.from(
              row.querySelectorAll('.column-player.column-self, .column-self')
            );
            for (const c of selfCells) {
              const cls = String(c.className || '');
              if (cls.includes('column-is-set')) continue;
              if (!isVisible(c)) continue;
              return c;
            }

            // Secondary: inferred self column index from table header/other rows.
            if (Number.isInteger(selfColIdx) && selfColIdx >= 0) {
              const rowCells = Array.from(row.querySelectorAll('th, td'));
              if (selfColIdx < rowCells.length) {
                const c = rowCells[selfColIdx];
                const cls = String(c.className || '');
                if ((cls.includes('column-player') || cls.includes('column-self')) && !cls.includes('column-is-set') && isVisible(c)) {
                  return c;
                }
              }
            }
            return null;
          };
          const findSetSelfCell = (row, selfColIdx) => {
            const selfCells = Array.from(
              row.querySelectorAll('.column-player.column-self, .column-self')
            );
            for (const c of selfCells) {
              const cls = String(c.className || '');
              if (!cls.includes('column-is-set')) continue;
              if (!isVisible(c)) continue;
              return c;
            }
            if (Number.isInteger(selfColIdx) && selfColIdx >= 0) {
              const rowCells = Array.from(row.querySelectorAll('th, td'));
              if (selfColIdx < rowCells.length) {
                const c = rowCells[selfColIdx];
                const cls = String(c.className || '');
                if ((cls.includes('column-player') || cls.includes('column-self')) && cls.includes('column-is-set') && isVisible(c)) {
                  return c;
                }
              }
            }
            return null;
          };
          const packHit = (cell, label, tableIdx, rowIdx) => {
            if (!cell) return null;
            try { cell.scrollIntoView({ block: 'center', inline: 'center' }); } catch (_) {}
            const rc = cell.getBoundingClientRect();
            const cells = Array.from(cell.parentElement ? cell.parentElement.querySelectorAll('th, td') : []);
            const cellIdx = cells.findIndex((x) => x === cell);
            return {
              ok: true,
              tableIndex: Number(tableIdx),
              rowIndex: Number(rowIdx),
              cellIndex: Number(cellIdx),
              label: String(label || ''),
              cls: String(cell.className || ''),
              clickX: Number(rc.left + rc.width / 2),
              clickY: Number(rc.top + rc.height / 2),
            };
          };

          const tables = Array.from(document.querySelectorAll('table.yacht-score-card'));
          for (let tableIdx = 0; tableIdx < tables.length; tableIdx += 1) {
            const table = tables[tableIdx];
            const rows = Array.from(table.querySelectorAll('tr'));
            const selfColIdx = findSelfColumnIndex(table);
            for (let rowIdx = 0; rowIdx < rows.length; rowIdx += 1) {
              const row = rows[rowIdx];
              const first = row.querySelector('th, td');
              if (!first) continue;
              const label = normalize(first.textContent || '');
              if (!label) continue;
              const found = findCategoryIndex(label);
              if (found !== idx) continue;

              const cell = pickSelfCell(row, selfColIdx);
              if (!cell) {
                const setCell = findSetSelfCell(row, selfColIdx);
                return {
                  ok: false,
                  reason: 'row-found-no-open-self-cell',
                  label,
                  usedValue: setCell ? parseIntFromText(setCell.textContent || '') : null,
                  setCls: setCell ? String(setCell.className || '') : '',
                  selfColIndex: Number(selfColIdx),
                };
              }
              const h = packHit(cell, label, tableIdx, rowIdx);
              if (h) return h;
            }

            // Fallback: fixed row-index mapping for the standard score card layout.
            const fbRowIdx = rowIndexFallbackMap[idx];
            if (Number.isInteger(fbRowIdx) && fbRowIdx >= 0 && fbRowIdx < rows.length) {
              const fbRow = rows[fbRowIdx];
              const fbLabelCell = fbRow ? fbRow.querySelector('th, td') : null;
              const fbLabel = normalize(fbLabelCell ? fbLabelCell.textContent || '' : '');
              const fbCell = fbRow ? pickSelfCell(fbRow, selfColIdx) : null;
              if (fbCell) {
                const h = packHit(fbCell, fbLabel || `row:${fbRowIdx}`, tableIdx, fbRowIdx);
                if (h) return h;
              } else if (fbRow) {
                const setCell = findSetSelfCell(fbRow, selfColIdx);
                if (setCell) {
                  return {
                    ok: false,
                    reason: 'row-found-no-open-self-cell',
                    label: fbLabel || `row:${fbRowIdx}`,
                    usedValue: parseIntFromText(setCell.textContent || ''),
                    setCls: String(setCell.className || ''),
                    selfColIndex: Number(selfColIdx),
                  };
                }
              }
            }
          }
          return { ok: false, reason: 'category-row-not-found', idx };
        }""",
            {"categoryIndex": int(category_index), "labelMap": CATEGORY_LABEL_CANDIDATES_JS},
        )
    except Exception as e:
        LAST_CATEGORY_CLICK_DEBUG = {
            "category_index": int(category_index),
            "stage": "evaluate-error",
            "err": f"{type(e).__name__}: {e}",
        }
        return False

    if not isinstance(hit, dict) or not bool(hit.get("ok")):
        LAST_CATEGORY_CLICK_DEBUG = {"category_index": int(category_index), "stage": "locate", "hit": hit}
        return False
    try:
        table_idx = int(hit.get("tableIndex"))
        row_idx = int(hit.get("rowIndex"))
        cell_idx = int(hit.get("cellIndex"))
    except Exception:
        LAST_CATEGORY_CLICK_DEBUG = {"category_index": int(category_index), "stage": "parse-hit", "hit": hit}
        return False
    if table_idx < 0 or row_idx < 0 or cell_idx < 0:
        LAST_CATEGORY_CLICK_DEBUG = {"category_index": int(category_index), "stage": "invalid-indices", "hit": hit}
        return False
    try:
        table_loc = page.locator("table.yacht-score-card").nth(table_idx)
        row_loc = table_loc.locator("tr").nth(row_idx)
        cell_loc = row_loc.locator("th, td").nth(cell_idx)
        cell_loc.click(timeout=1500, force=True)
        LAST_CATEGORY_CLICK_DEBUG = {
            "category_index": int(category_index),
            "stage": "clicked",
            "table": table_idx,
            "row": row_idx,
            "cell": cell_idx,
            "label": hit.get("label"),
            "cls": hit.get("cls"),
        }
        return True
    except Exception as e:
        # Occasionally table rows are re-rendered between evaluate and locator.click.
        # Retry once with direct viewport coordinates from the evaluate hit.
        try:
            x = float(hit.get("clickX"))
            y = float(hit.get("clickY"))
            page.mouse.click(x, y)
            LAST_CATEGORY_CLICK_DEBUG = {
                "category_index": int(category_index),
                "stage": "clicked-mouse-fallback",
                "table": table_idx,
                "row": row_idx,
                "cell": cell_idx,
                "label": hit.get("label"),
                "cls": hit.get("cls"),
                "x": x,
                "y": y,
            }
            return True
        except Exception:
            pass
        LAST_CATEGORY_CLICK_DEBUG = {
            "category_index": int(category_index),
            "stage": "locator-click",
            "table": table_idx,
            "row": row_idx,
            "cell": cell_idx,
            "label": hit.get("label"),
            "cls": hit.get("cls"),
            "err": f"{type(e).__name__}: {e}",
        }
        return False


def mark_category_locally_used(
    tracker: LiveYachtTracker,
    category_index: int,
    value: Optional[int] = None,
) -> bool:
    idx = int(category_index)
    if idx < 0 or idx >= NUM_CATEGORIES:
        return False
    ws_key = CATEGORY_INDEX_TO_WS_KEY.get(idx)
    if not ws_key:
        return False
    uid = tracker.my_user_id
    if not isinstance(uid, str) or not uid:
        return False

    node = tracker.users.get(uid)
    if not isinstance(node, dict):
        node = {}
        tracker.users[uid] = node
    data = node.get("data")
    if not isinstance(data, dict):
        data = {}
        node["data"] = data

    score_val = 0
    if value is not None:
        try:
            score_val = max(0, int(value))
        except Exception:
            score_val = 0

    data[ws_key] = int(score_val)
    if f"{ws_key}_claim" not in data and f"{ws_key}Claim" not in data:
        data[f"{ws_key}_claim"] = []

    try:
        if int(tracker.dom_scorecard[idx]) < 0:
            tracker.dom_scorecard[idx] = int(score_val)
    except Exception:
        pass
    return True


def click_zero_score_confirm(page) -> bool:
    """
    Confirm the warning modal shown when choosing a 0-point category.
    """
    return bool(
        page.evaluate(
            """(payload) => {
              const t1 = payload.t1;
              const t2 = payload.t2;
              const ok = payload.ok;
              const text = String(document.body?.innerText || '').replace(/\\s+/g, ' ');
              if (!text.includes(t1) && !text.includes(t2)) return false;

              const normalize = (x) => String(x || '').replace(/\\s+/g, ' ').trim();
              for (const b of Array.from(document.querySelectorAll('button'))) {
                const txt = normalize(b.textContent || '');
                if (!txt || !txt.includes(ok)) continue;
                const r = b.getBoundingClientRect();
                const s = window.getComputedStyle(b);
                const visible = r.width > 0 && r.height > 0 && s.display !== 'none' && s.visibility !== 'hidden';
                if (!visible || b.disabled) continue;
                b.click();
                return true;
              }
              return false;
            }""",
            {"t1": KOR_ZERO_SCORE_WARNING_1, "t2": KOR_ZERO_SCORE_WARNING_2, "ok": KOR_CONFIRM},
        )
    )


def is_match_end_screen(page) -> bool:
    return bool(
        page.evaluate(
            """(payload) => {
              const endText = payload.endText;
              const leaveText = payload.leaveText;
              const normalize = (x) => String(x || '').replace(/\\s+/g, ' ').trim();
              const bodyText = normalize(document.body?.innerText || '');
              if (!bodyText.includes(endText)) return false;

              for (const b of Array.from(document.querySelectorAll('button, [role="button"]'))) {
                const txt = normalize(b.textContent || '');
                if (!txt || !txt.includes(leaveText)) continue;
                const r = b.getBoundingClientRect();
                const s = window.getComputedStyle(b);
                const visible = r.width > 0 && r.height > 0 && s.display !== 'none' && s.visibility !== 'hidden';
                if (!visible) continue;
                return true;
              }
              return false;
            }""",
            {"endText": KOR_MATCH_END, "leaveText": KOR_MATCH_LEAVE},
        )
    )


def click_match_leave_confirm(page) -> bool:
    """
    Confirm leave-match popup only.
    """
    return bool(
        page.evaluate(
            """(payload) => {
              const ok = payload.ok;
              const cancel = payload.cancel;
              const normalize = (x) => String(x || '').replace(/\\s+/g, ' ').trim();
              const visible = (el) => {
                if (!el) return false;
                const r = el.getBoundingClientRect();
                const s = window.getComputedStyle(el);
                return r.width > 0 && r.height > 0 && s.display !== 'none' && s.visibility !== 'hidden';
              };

              const clickOkIn = (root) => {
                if (!root) return false;
                const btns = Array.from(root.querySelectorAll('button, [role="button"]'))
                  .filter((b) => visible(b) && !b.disabled);
                if (btns.length <= 0) return false;

                for (const b of btns) {
                  const txt = normalize(b.textContent || '');
                  if (txt && txt.includes(ok)) {
                    b.click();
                    return true;
                  }
                }

                for (const b of btns) {
                  const txt = normalize(b.textContent || '');
                  if (!txt) continue;
                  if (
                    txt.includes('나가기') ||
                    txt.includes('종료') ||
                    txt.toLowerCase() === 'ok' ||
                    txt.toLowerCase() === 'yes'
                  ) {
                    b.click();
                    return true;
                  }
                }

                for (const b of btns) {
                  const txt = normalize(b.textContent || '');
                  if (txt && cancel && txt.includes(cancel)) continue;
                  b.click();
                  return true;
                }
                return false;
              };

              const modalSelectors = [
                '[role="dialog"]',
                '.modal',
                '.popup',
                '[class*="modal"]',
                '[class*="popup"]'
              ];
              const hasLeaveContext = (txt) =>
                txt.includes('매치') && (txt.includes('나가') || txt.includes('종료') || txt.includes('정말'));

              for (const sel of modalSelectors) {
                for (const node of Array.from(document.querySelectorAll(sel))) {
                  if (!visible(node)) continue;
                  const txt = normalize(node.textContent || '');
                  if (txt && hasLeaveContext(txt) && clickOkIn(node)) return true;
                }
              }

              for (const sel of modalSelectors) {
                for (const node of Array.from(document.querySelectorAll(sel))) {
                  if (!visible(node)) continue;
                  if (clickOkIn(node)) return true;
                }
              }

              const bodyText = normalize(document.body?.innerText || '');
              if (hasLeaveContext(bodyText)) {
                if (clickOkIn(document)) return true;
              }
              return false;
            }""",
            {"ok": KOR_CONFIRM, "cancel": KOR_CANCEL},
        )
    )


def read_dom_hint(page) -> Dict[str, Any]:
    try:
        return page.evaluate(
            """(payload) => {
              const clean = (text) => String(text || '').replace(/\\s+/g, ' ').trim();
              const parseIntFromText = (text) => {
                const m = String(text || '').match(/-?\\d+/);
                return m ? parseInt(m[0], 10) : null;
              };
              const isLikelyName = (text) => {
                const s = clean(text || '');
                if (!s) return false;
                const compact = s.replace(/\\s+/g, '');
                if (!compact) return false;
                if (/^-?\\d+$/.test(compact)) return false;
                if (compact.length > 40) return false;
                const low = compact.toLowerCase();
                const blocked = new Set([
                  'sum', 'bonus', 'total', 'totalscore',
                  '합계', '보너스', '총점'
                ]);
                if (blocked.has(low)) return false;
                return /[a-zA-Z가-힣]/.test(compact);
              };

              const rollBtn = document.querySelector('.dice-turn-wrapper button');
              const turnB = document.querySelector('.dice-turn-wrapper b');
              const wrap = document.querySelector('.dice-turn-wrapper');

              let visible = false;
              let enabled = false;
              let txt = null;
              if (rollBtn) {
                const r = rollBtn.getBoundingClientRect();
                const style = window.getComputedStyle(rollBtn);
                visible = r.width > 0 && r.height > 0 && style.display !== 'none' && style.visibility !== 'hidden';
                enabled = !rollBtn.disabled;
                txt = clean(rollBtn.textContent || '');
              }

              const domScorecard = new Array(13).fill(null);
              const labelMap = payload.labelMap || {};
              const scoreTable = document.querySelector('table.yacht-score-card');
              let selfName = null;
              if (scoreTable) {
                const rows = Array.from(scoreTable.querySelectorAll('tr'));
                const compact = (x) => clean(x).replace(/[^a-z0-9가-힣]/g, '');
                const rowIndexFallbackMap = {
                  0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6,
                  6: 11, 7: 12, 8: 13, 9: 14, 10: 15, 11: 16, 12: 17
                };
                const findCategoryIndex = (rowLabel) => {
                  const rowCompact = compact(rowLabel);
                  for (const [k, cands] of Object.entries(labelMap)) {
                    const idx = Number(k);
                    if (!Number.isInteger(idx)) continue;
                    if (!Array.isArray(cands)) continue;
                    for (const cand of cands) {
                      const c = clean(String(cand || '').toLowerCase());
                      if (!c) continue;
                      if (
                        rowLabel === c ||
                        rowLabel.startsWith(c + ' ') ||
                        rowCompact === compact(c)
                      ) {
                        return idx;
                      }
                    }
                  }
                  return null;
                };
                let selfColIdx = -1;
                for (const row of rows) {
                  const cells = Array.from(row.querySelectorAll('th, td'));
                  for (let i = 0; i < cells.length; i += 1) {
                    const cls = String(cells[i].className || '');
                    if (cls.includes('column-self')) {
                      selfColIdx = i;
                      break;
                    }
                  }
                  if (selfColIdx >= 0) break;
                }

                if (!selfName) {
                  const node = scoreTable.querySelector(
                    '.column-self .profile-name, .column-self .name, .column-self .user-name, .column-self [class*="name"]'
                  );
                  if (node && isLikelyName(node.textContent || '')) {
                    selfName = clean(node.textContent || '');
                  }
                }

                if (!selfName && selfColIdx >= 0) {
                  for (const row of rows.slice(0, 4)) {
                    const cells = Array.from(row.querySelectorAll('th, td'));
                    if (selfColIdx < 0 || selfColIdx >= cells.length) continue;
                    const cell = cells[selfColIdx];
                    const txt = clean(cell.textContent || '');
                    if (isLikelyName(txt)) {
                      selfName = txt;
                      break;
                    }
                  }
                }

                const pickCommittedSelfCell = (row) => {
                  if (!row) return null;
                  const candidates = Array.from(
                    row.querySelectorAll('.column-player.column-self, .column-self')
                  );
                  for (const c of candidates) {
                    const cls = String(c.className || '');
                    if (!cls.includes('column-is-set')) continue;
                    return c;
                  }
                  if (selfColIdx >= 0) {
                    const cells = Array.from(row.querySelectorAll('th, td'));
                    if (selfColIdx < cells.length) {
                      const c = cells[selfColIdx];
                      const cls = String(c.className || '');
                      if (
                        (cls.includes('column-player') || cls.includes('column-self')) &&
                        cls.includes('column-is-set')
                      ) {
                        return c;
                      }
                    }
                  }
                  return null;
                };

                for (const row of rows) {
                  const first = row.querySelector('th, td');
                  if (!first) continue;
                  const rowLabel = clean(first.textContent || '').toLowerCase();
                  if (!rowLabel) continue;
                  const idx = findCategoryIndex(rowLabel);
                  if (idx === null || idx < 0 || idx >= 13) continue;
                  const selfCell = pickCommittedSelfCell(row);
                  if (!selfCell) continue;
                  const val = parseIntFromText(selfCell.textContent || '');
                  domScorecard[idx] = (val !== null) ? val : 0;
                }

                // Fallback by known row indices if label match misses.
                for (const [k, ridxRaw] of Object.entries(rowIndexFallbackMap)) {
                  const idx = Number(k);
                  const ridx = Number(ridxRaw);
                  if (!Number.isInteger(idx) || !Number.isInteger(ridx)) continue;
                  if (idx < 0 || idx >= 13) continue;
                  if (domScorecard[idx] !== null) continue;
                  if (ridx < 0 || ridx >= rows.length) continue;
                  const row = rows[ridx];
                  const selfCell = pickCommittedSelfCell(row);
                  if (!selfCell) continue;
                  const val = parseIntFromText(selfCell.textContent || '');
                  domScorecard[idx] = (val !== null) ? val : 0;
                }
              }

              const turnText = wrap ? clean(wrap.textContent || '') : null;
              const rolling = Boolean(
                (turnText && turnText.includes(payload.rollingText)) ||
                (txt && txt.includes(payload.rollingText))
              );

              return {
                turn_name: turnB ? clean(turnB.textContent || '') : null,
                roll_visible: visible,
                roll_enabled: enabled,
                roll_text: txt,
                turn_text: turnText,
                rolling,
                self_name: selfName,
                dom_scorecard: domScorecard
              };
            }""",
            {"rollingText": KOR_ROLLING, "labelMap": CATEGORY_LABEL_CANDIDATES_JS},
        )
    except Exception as e:
        return {"_error": f"{type(e).__name__}: {e}"}


def capture_debug_snapshot(
    page,
    tracker: LiveYachtTracker,
    rec: Optional[Dict[str, Any]],
    tag: str,
    out_dir: str,
) -> Optional[str]:
    try:
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        mid = str(tracker.match_id) if tracker.match_id is not None else "none"
        shot_path = os.path.join(out_dir, f"{ts}_{tag}_mid{mid}_r{int(tracker.dice_rolls)}.png")
        json_path = os.path.join(out_dir, f"{ts}_{tag}_mid{mid}_r{int(tracker.dice_rolls)}.json")

        page.screenshot(path=shot_path, full_page=True)
        dom_hint = read_dom_hint(page)
        dom_snapshot = page.evaluate(
            """() => {
              const normalize = (x) => String(x || '').replace(/\\s+/g, ' ').trim();
              const visible = (el) => {
                if (!el) return false;
                const r = el.getBoundingClientRect();
                const s = window.getComputedStyle(el);
                return r.width > 0 && r.height > 0 && s.display !== 'none' && s.visibility !== 'hidden';
              };

              const buttons = Array.from(document.querySelectorAll('button, [role="button"]'))
                .filter((el) => visible(el))
                .map((el) => ({
                  text: normalize(el.textContent || ''),
                  className: String(el.className || ''),
                  disabled: !!el.disabled
                }))
                .slice(0, 80);

              const rows = Array.from(document.querySelectorAll('table.yacht-score-card tr')).map((row) => {
                const cells = Array.from(row.querySelectorAll('th, td')).map((c) => ({
                  text: normalize(c.textContent || ''),
                  className: String(c.className || ''),
                }));
                return { cells };
              });

              const dialogs = Array.from(document.querySelectorAll('[role="dialog"], .modal, .popup, [class*="modal"], [class*="popup"]'))
                .filter((el) => visible(el))
                .map((el) => ({
                  className: String(el.className || ''),
                  text: normalize(el.textContent || '').slice(0, 800),
                }));

              return {
                url: location.href,
                bodyTextHead: normalize(document.body?.innerText || '').slice(0, 1500),
                buttons,
                scoreRows: rows,
                dialogs,
              };
            }"""
        )

        payload = {
            "tag": tag,
            "ts": ts,
            "url": page.url,
            "match_id": tracker.match_id,
            "my_user_id": tracker.my_user_id,
            "turn_user_id": tracker.current_turn_user_id,
            "game_state": tracker.game_state,
            "my_turn": tracker.my_turn,
            "dice_rolls": int(tracker.dice_rolls),
            "dice_values": {str(k): int(v) for k, v in tracker.dice_values.items()},
            "inside": list(tracker.inside),
            "rec": rec,
            "dom_hint": dom_hint,
            "dom_snapshot": dom_snapshot,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[dbg] snapshot saved: {shot_path}")
        return shot_path
    except Exception as e:
        print(f"[warn] snapshot-failed: {type(e).__name__}: {e}")
        return None


def try_auto_start(page) -> bool:
    """
    Best-effort:
    - guest login
    - random opponent queue
    - match start
    """
    changed = False

    # If we are still in the game-lobby page, open Yacht tile first.
    cur_url = page.url or ""
    in_match_url = bool(MATCH_URL_RE.search(cur_url))

    if "/yacht" not in cur_url:
        if click_anchor_href_contains(page, "/yacht"):
            return True
        if click_clickable_contains(page, "요트"):
            return True

    if not in_match_url:
        if click_button_contains(page, KOR_GUEST_PLAY) or click_clickable_contains(page, KOR_GUEST_PLAY):
            changed = True

        # random opponent queue button
        if click_button_contains(page, KOR_RANDOM_MATCH) or click_clickable_contains(page, KOR_RANDOM_MATCH):
            changed = True
        elif click_button_by_class(page, "button.icon-solid.input-submit.no-select.success.large.full-width"):
            changed = True

    # explicit match start
    if click_button_contains(page, KOR_MATCH_START) or click_clickable_contains(page, KOR_MATCH_START):
        changed = True

    return changed


def format_action(action: str, rec: Optional[Dict[str, Any]]) -> str:
    if rec is None:
        return action
    if rec.get("action_type") == "select":
        return f"{action} ({rec.get('category_ko')} {rec.get('predicted_score_now')}??"
    if rec.get("action_type") == "roll":
        return f"{action} (?좎? {rec.get('keep_values', [])})"
    return action




def get_last_category_click_debug() -> Dict[str, Any]:
    if isinstance(LAST_CATEGORY_CLICK_DEBUG, dict):
        return LAST_CATEGORY_CLICK_DEBUG
    return {}
