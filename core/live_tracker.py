from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

import numpy as np

from core.yacht_core import NUM_CATEGORIES, NUM_DICE, ROLL_ACTIONS


WS_EVENT_PATTERN = re.compile(r"^42\d*\[")
USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9]{6,}$")

CATEGORY_KEY_TO_INDEX = {
    "ones": 0,
    "twos": 1,
    "threes": 2,
    "fours": 3,
    "fives": 4,
    "sixes": 5,
    "threeOfAKind": 6,
    "fourOfAKind": 7,
    "fullHouse": 8,
    "smallStraight": 9,
    "largeStraight": 10,
    "yacht": 11,
    "chance": 12,
}


def parse_socketio_event(payload: str) -> tuple[Optional[str], Any]:
    if not isinstance(payload, str):
        return None, None
    if not payload.startswith("42") or not WS_EVENT_PATTERN.match(payload):
        return None, None
    idx = payload.find("[")
    if idx < 0:
        return None, None
    try:
        arr = json.loads(payload[idx:])
    except Exception:
        return None, None
    if not isinstance(arr, list) or not arr:
        return None, None
    if not isinstance(arr[0], str):
        return None, None
    event = arr[0]
    body = arr[1] if len(arr) > 1 else None
    return event, body


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _camel_to_snake(name: str) -> str:
    out = []
    for ch in name:
        if ch.isupper():
            out.append("_")
            out.append(ch.lower())
        else:
            out.append(ch)
    s = "".join(out)
    return s[1:] if s.startswith("_") else s


CATEGORY_KEY_VARIANTS_LOWER = {
    v.lower() for k in CATEGORY_KEY_TO_INDEX.keys() for v in (k, _camel_to_snake(k))
}


def _is_probable_user_id(x: Any) -> bool:
    if not isinstance(x, str):
        return False
    s = x.strip()
    if not s:
        return False
    if s.lower() in CATEGORY_KEY_VARIANTS_LOWER:
        return False
    if not USER_ID_PATTERN.fullmatch(s):
        return False
    return True


class LiveYachtTracker:
    def __init__(self) -> None:
        self.match_id: Optional[str] = None
        self.my_user_id: Optional[str] = None
        self.my_profile_name: Optional[str] = None
        self.current_turn_user_id: Optional[str] = None
        self._prev_turn_user_id: Optional[str] = None
        self.my_has_rolled_this_turn: bool = False
        self.game_state: Optional[str] = None
        self.dice_rolls: int = 0

        # dice slot index is "1".."5"
        self.dice_values: Dict[str, int] = {str(i): 3 for i in range(1, 6)}
        self.inside: list[str] = [str(i) for i in range(1, 6)]
        self.dom_scorecard = np.full(NUM_CATEGORIES, -1, dtype=np.int32)

        self.users: Dict[str, Dict[str, Any]] = {}
        self._last_hash: Optional[str] = None
        self.dom_turn_name: Optional[str] = None
        self.dom_roll_visible: bool = False
        self.dom_roll_enabled: bool = False
        self.dom_roll_text: Optional[str] = None

    @staticmethod
    def _norm_name(x: Any) -> str:
        if not isinstance(x, str):
            return ""
        return "".join(str(x).lower().split())

    def _user_profile_name(self, user_id: Optional[str]) -> str:
        if not isinstance(user_id, str) or not user_id:
            return ""
        node = self.users.get(user_id, {})
        profile = node.get("profile", {}) if isinstance(node.get("profile"), dict) else {}
        name = profile.get("name")
        return str(name) if isinstance(name, str) else ""

    def _resolve_user_id_by_name(self, profile_name: str) -> Optional[str]:
        target = self._norm_name(profile_name)
        if not target:
            return None
        hits = []
        for uid, node in self.users.items():
            if not _is_probable_user_id(uid):
                continue
            profile = node.get("profile", {}) if isinstance(node.get("profile"), dict) else {}
            name = profile.get("name")
            if self._norm_name(name) == target:
                hits.append(uid)
        if len(hits) == 1:
            return str(hits[0])
        return None

    def _reset_for_new_match(self, match_id: Optional[str]) -> None:
        self.match_id = match_id
        self.current_turn_user_id = None
        self._prev_turn_user_id = None
        self.my_has_rolled_this_turn = False
        self.game_state = None
        self.dice_rolls = 0
        self.dice_values = {str(i): 3 for i in range(1, 6)}
        self.inside = [str(i) for i in range(1, 6)]
        self.dom_scorecard = np.full(NUM_CATEGORIES, -1, dtype=np.int32)
        # Match context is isolated; user ids can change between matches.
        self.users = {}
        self.my_user_id = None
        self.my_profile_name = None

    def _merge_user_data(self, user_id: str, patch: Dict[str, Any]) -> None:
        if user_id not in self.users:
            self.users[user_id] = {"data": {}}
        node = self.users[user_id]
        for k, v in patch.items():
            if isinstance(v, dict) and isinstance(node.get(k), dict):
                node[k].update(v)
            else:
                node[k] = v

    def _set_my_user_id_if_possible(self) -> None:
        # First, if we already know our profile name, resolve to user id by exact name match.
        if not self.my_user_id and isinstance(self.my_profile_name, str) and self.my_profile_name:
            resolved = self._resolve_user_id_by_name(self.my_profile_name)
            if isinstance(resolved, str) and resolved:
                self.my_user_id = resolved

        # If id is known, fill profile name from user data when available.
        if self.my_user_id:
            prof = self._user_profile_name(self.my_user_id)
            if prof and self._norm_name(prof) != self._norm_name(self.my_profile_name):
                self.my_profile_name = prof
            return

        # No id yet: only infer automatically when exactly one non-bot exists.
        candidates = []
        for uid, u in self.users.items():
            if not _is_probable_user_id(uid):
                continue
            if not bool(u.get("bot", False)):
                candidates.append(uid)
        if len(candidates) != 1:
            return
        self.my_user_id = str(candidates[0])
        prof = self._user_profile_name(self.my_user_id)
        if prof:
            self.my_profile_name = prof

    def _update_from_game_create(self, body: Dict[str, Any]) -> None:
        data = body.get("data", {}) if isinstance(body, dict) else {}
        new_match_id = str(data.get("id")) if data.get("id") is not None else self.match_id
        if new_match_id != self.match_id:
            self._reset_for_new_match(new_match_id)
        else:
            self.match_id = new_match_id
        self.game_state = data.get("state") or self.game_state

        users = data.get("users", {})
        if isinstance(users, dict):
            for uid, u in users.items():
                if _is_probable_user_id(uid) and isinstance(u, dict):
                    self._merge_user_data(uid, u)
        self._set_my_user_id_if_possible()

        cur = data.get("current", {})
        if isinstance(cur, dict):
            if "turn" in cur:
                turn_id = cur.get("turn")
                if _is_probable_user_id(turn_id):
                    self._prev_turn_user_id = self.current_turn_user_id
                    self.current_turn_user_id = turn_id
                    if self.current_turn_user_id != self._prev_turn_user_id:
                        self.my_has_rolled_this_turn = False
            if "diceRolls" in cur:
                self.dice_rolls = _safe_int(cur.get("diceRolls"), self.dice_rolls)
                if self.current_turn_user_id == self.my_user_id and self.dice_rolls > 0:
                    self.my_has_rolled_this_turn = True
            if isinstance(cur.get("diceList"), dict):
                for k, v in cur["diceList"].items():
                    self.dice_values[str(k)] = _safe_int(v, self.dice_values.get(str(k), 3))
            if isinstance(cur.get("diceInside"), list):
                self.inside = [str(x) for x in cur.get("diceInside", [])]

    def _update_from_game_user(self, body: Any) -> None:
        if not isinstance(body, list):
            return
        for item in body:
            if not isinstance(item, dict):
                continue
            action = item.get("action")
            uid = item.get("id")
            data = item.get("data")
            if not _is_probable_user_id(uid) or not isinstance(data, dict):
                continue
            if action in ("ADD", "UPDATE"):
                self._merge_user_data(uid, data)
        self._set_my_user_id_if_possible()

    def _update_from_game_update(self, body: Dict[str, Any]) -> None:
        if not isinstance(body, dict):
            return
        if "state" in body:
            self.game_state = body.get("state")
        cur = body.get("current", {})
        if isinstance(cur, dict):
            if "turn" in cur:
                turn_id = cur.get("turn")
                if _is_probable_user_id(turn_id):
                    self._prev_turn_user_id = self.current_turn_user_id
                    self.current_turn_user_id = turn_id
                    if self.current_turn_user_id != self._prev_turn_user_id:
                        # new turn started: first roll not done yet
                        self.my_has_rolled_this_turn = False
                        self.dice_rolls = 0
            if "diceRolls" in cur:
                self.dice_rolls = _safe_int(cur.get("diceRolls"), self.dice_rolls)
                if self.current_turn_user_id == self.my_user_id and self.dice_rolls > 0:
                    self.my_has_rolled_this_turn = True
            if isinstance(cur.get("diceList"), dict):
                for k, v in cur["diceList"].items():
                    self.dice_values[str(k)] = _safe_int(v, self.dice_values.get(str(k), 3))
            if isinstance(cur.get("diceInside"), list):
                self.inside = [str(x) for x in cur.get("diceInside", [])]

    def _update_from_game_action(self, body: Dict[str, Any], direction: str) -> None:
        if not isinstance(body, dict):
            return
        typ = body.get("type")
        data = body.get("data", {})
        if not isinstance(data, dict):
            return

        if typ == "ROLL":
            roller_id = data.get("id")
            if _is_probable_user_id(roller_id):
                self.current_turn_user_id = roller_id
                if direction == "sent":
                    self.my_user_id = roller_id
            faces = data.get("faces", {})
            if isinstance(faces, dict):
                for k, v in faces.items():
                    self.dice_values[str(k)] = _safe_int(v, self.dice_values.get(str(k), 3))
            if isinstance(data.get("inside"), list):
                self.inside = [str(x) for x in data.get("inside", [])]
            # receiving a ROLL action usually means at least the first roll has happened.
            if self.current_turn_user_id == self.my_user_id and self.dice_rolls <= 0:
                self.dice_rolls = 1
            if self.current_turn_user_id == self.my_user_id:
                self.my_has_rolled_this_turn = True

        elif typ == "INSIDE":
            if isinstance(data.get("inside"), list):
                self.inside = [str(x) for x in data.get("inside", [])]

        elif typ == "SELECTION":
            # Selection data may arrive faster than game_user update.
            user_id = data.get("userId")
            if not _is_probable_user_id(user_id):
                user_id = None
            if user_id is None and direction == "sent":
                # Outgoing selection is made by this client.
                if _is_probable_user_id(self.my_user_id):
                    user_id = self.my_user_id
                elif _is_probable_user_id(self.current_turn_user_id):
                    user_id = self.current_turn_user_id
            cat_key = data.get("type")
            patch = data.get("data", {})
            if isinstance(user_id, str) and user_id:
                if user_id not in self.users:
                    self.users[user_id] = {"data": {}}
                if "data" not in self.users[user_id] or not isinstance(self.users[user_id]["data"], dict):
                    self.users[user_id]["data"] = {}
                if direction == "sent" and _is_probable_user_id(user_id):
                    self.my_user_id = user_id
                # Merge patch if available.
                if isinstance(patch, dict):
                    self.users[user_id]["data"].update(patch)

                # Optimistically close the selected category to avoid duplicate recommendation
                # before game_user update arrives.
                if isinstance(cat_key, str) and cat_key:
                    if isinstance(patch, dict) and cat_key in patch:
                        raw_val = patch.get(cat_key)
                        self.users[user_id]["data"][cat_key] = _safe_int(raw_val, 0) if raw_val is not None else 0
                    else:
                        self.users[user_id]["data"][cat_key] = _safe_int(
                            self.users[user_id]["data"].get(cat_key), 0
                        )
                    claim_key_snake = f"{cat_key}_claim"
                    claim_key_camel = f"{cat_key}Claim"
                    if claim_key_snake not in self.users[user_id]["data"] and claim_key_camel not in self.users[user_id]["data"]:
                        self.users[user_id]["data"][claim_key_snake] = []

        # If we sent a local roll action, pre-mark inside to reduce UI lag in hint updates.
        if direction == "sent" and typ == "ROLL" and isinstance(data.get("inside"), list):
            self.inside = [str(x) for x in data.get("inside", [])]
            if self.my_user_id:
                self.current_turn_user_id = self.my_user_id
            if self.dice_rolls <= 0:
                self.dice_rolls = 1
            self.my_has_rolled_this_turn = True

    def apply_dom_hint(self, hint: Dict[str, Any]) -> bool:
        """
        Fallback turn detection from DOM, used when websocket turn updates lag.
        """
        changed = False
        if not isinstance(hint, dict):
            return False

        turn_name = hint.get("turn_name")
        self_name = hint.get("self_name")
        roll_enabled = bool(hint.get("roll_enabled"))
        roll_visible = bool(hint.get("roll_visible"))
        roll_text = hint.get("roll_text")
        dom_scorecard = hint.get("dom_scorecard")
        self.dom_turn_name = turn_name if isinstance(turn_name, str) else None
        self.dom_roll_visible = bool(roll_visible)
        self.dom_roll_enabled = bool(roll_enabled)
        self.dom_roll_text = roll_text if isinstance(roll_text, str) else None

        if isinstance(self_name, str):
            self_name_clean = self_name.strip()
            if self_name_clean and self._norm_name(self_name_clean) != self._norm_name(self.my_profile_name):
                self.my_profile_name = self_name_clean
                changed = True
            resolved_uid = self._resolve_user_id_by_name(self_name_clean)
            if isinstance(resolved_uid, str) and resolved_uid and resolved_uid != self.my_user_id:
                self.my_user_id = resolved_uid
                changed = True

        turn_norm = self._norm_name(turn_name)
        my_norm = self._norm_name(self.my_profile_name)
        turn_name_likely_player = False
        if isinstance(turn_name, str) and turn_name:
            turn_low = turn_norm
            blocked_tokens = (
                "굴리기",
                "남은횟수없음",
                "남은횟수",
                "rolling",
                "reroll",
                "lastroll",
                "turn",
                "state",
                "ready",
                "start",
                "match",
            )
            if turn_low and not any(tok in turn_low for tok in blocked_tokens):
                turn_name_likely_player = True

        # If the UI says it's my name's turn, trust it.
        if (
            isinstance(turn_name, str)
            and turn_name
            and isinstance(self.my_profile_name, str)
            and self.my_profile_name
            and turn_norm
            and turn_norm == my_norm
            and self.my_user_id
            and self.current_turn_user_id != self.my_user_id
        ):
            self.current_turn_user_id = self.my_user_id
            changed = True
        # If UI explicitly shows another player's name, clear stale "my turn".
        elif (
            isinstance(turn_name, str)
            and turn_name
            and isinstance(self.my_profile_name, str)
            and self.my_profile_name
            and turn_norm
            and my_norm
            and turn_name_likely_player
            and turn_norm != my_norm
            and self.current_turn_user_id == self.my_user_id
        ):
            self.current_turn_user_id = None
            changed = True

        # If roll button is visible+enabled on local client, it is effectively my turn.
        if self.my_user_id and roll_visible and roll_enabled and self.current_turn_user_id != self.my_user_id:
            self.current_turn_user_id = self.my_user_id
            changed = True

        if self.current_turn_user_id == self.my_user_id and isinstance(roll_text, str):
            # If UI text indicates reroll phase, mark that first roll already happened.
            txt = roll_text.lower()
            if ("다시" in txt) or ("마지막" in txt) or ("reroll" in txt) or ("last roll" in txt):
                if not self.my_has_rolled_this_turn:
                    self.my_has_rolled_this_turn = True
                    changed = True
        if self.current_turn_user_id == self.my_user_id and int(self.dice_rolls) > 0 and not self.my_has_rolled_this_turn:
            self.my_has_rolled_this_turn = True
            changed = True

        if isinstance(dom_scorecard, list) and len(dom_scorecard) == NUM_CATEGORIES:
            parsed = np.full(NUM_CATEGORIES, -1, dtype=np.int32)
            for i, v in enumerate(dom_scorecard):
                if v is None:
                    parsed[i] = -1
                else:
                    parsed[i] = _safe_int(v, -1)
            if not np.array_equal(parsed, self.dom_scorecard):
                self.dom_scorecard = parsed
                changed = True

        return changed

    def apply_event(self, event: str, body: Any, direction: str) -> bool:
        """
        Returns True if state changed in a way that may affect recommendation.
        """
        if event == "user_update" and isinstance(body, dict):
            uid = body.get("id")
            if _is_probable_user_id(uid):
                self.my_user_id = uid
                self._merge_user_data(uid, body)
        elif event == "game_create":
            self._update_from_game_create(body if isinstance(body, dict) else {})
        elif event == "game_user":
            self._update_from_game_user(body)
        elif event == "game_update":
            self._update_from_game_update(body if isinstance(body, dict) else {})
        elif event == "game_action":
            self._update_from_game_action(body if isinstance(body, dict) else {}, direction)
        else:
            return False
        return True

    @property
    def my_turn(self) -> bool:
        return bool(self.my_user_id) and (self.current_turn_user_id == self.my_user_id)

    def _my_scorecard(self) -> np.ndarray:
        arr = np.full(NUM_CATEGORIES, -1, dtype=np.int32)
        if not self.my_user_id:
            ws_arr = arr
        else:
            user = self.users.get(self.my_user_id, {})
            data = user.get("data", {}) if isinstance(user.get("data"), dict) else {}
            ws_arr = np.full(NUM_CATEGORIES, -1, dtype=np.int32)
            for k, idx in CATEGORY_KEY_TO_INDEX.items():
                snake_k = _camel_to_snake(k)
                candidate_keys = [k, snake_k]
                claim_keys = [f"{k}_claim", f"{k}Claim", f"{snake_k}_claim", f"{snake_k}Claim"]
                has_claim = any(ck in data for ck in claim_keys)

                score_key = next((ck for ck in candidate_keys if ck in data and data.get(ck) is not None), None)
                if score_key is None:
                    score_key = next((ck for ck in candidate_keys if ck in data), None)
                if score_key is None:
                    # Some updates may omit raw score but keep claim metadata.
                    ws_arr[idx] = 0 if has_claim else -1
                    continue

                v = data.get(score_key, None)
                if v is None:
                    ws_arr[idx] = 0 if has_claim else -1
                    continue

                # If value is present but non-numeric, treat as used(0) rather than open.
                ws_arr[idx] = _safe_int(v, 0)

        arr = ws_arr.copy()
        # DOM score table is authoritative for what is visibly already filled.
        for i in range(NUM_CATEGORIES):
            if int(self.dom_scorecard[i]) >= 0:
                arr[i] = int(self.dom_scorecard[i])
        return arr

    def _dice_array(self) -> np.ndarray:
        vals = []
        for i in range(1, NUM_DICE + 1):
            vals.append(_safe_int(self.dice_values.get(str(i), 3), 3))
        return np.array(vals, dtype=np.int32)

    def state_signature(self) -> str:
        score = self._my_scorecard().tolist()
        dice = self._dice_array().tolist()
        payload = {
            "match_id": self.match_id,
            "my_id": self.my_user_id,
            "turn": self.current_turn_user_id,
            "dice_rolls": int(self.dice_rolls),
            "my_has_rolled_this_turn": bool(self.my_has_rolled_this_turn),
            "state": self.game_state,
            "dice": dice,
            "inside": list(self.inside),
            "score": score,
        }
        s = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return s

    def recommend_dp(self, planner: Any) -> Optional[Dict[str, Any]]:
        if not self.my_turn:
            # DOM fallback: sometimes websocket turn id can lag during category selection.
            dom_turn = self._norm_name(self.dom_turn_name)
            my_turn_name = self._norm_name(self.my_profile_name)
            if (
                self.my_user_id
                and self.current_turn_user_id is None
                and dom_turn
                and my_turn_name
                and dom_turn == my_turn_name
            ):
                self.current_turn_user_id = self.my_user_id

        if not self.my_turn:
            return None

        scorecard = self._my_scorecard()
        dice = self._dice_array().tolist()
        rerolls_left = int(max(0, 3 - int(self.dice_rolls)))
        first_roll_required = bool((not self.my_has_rolled_this_turn) and int(self.dice_rolls) <= 0)
        rec = planner.recommend(
            scorecard=scorecard,
            dice_values=dice,
            rerolls_left=rerolls_left,
            first_roll_required=first_roll_required,
        )

        if rec.get("action_type") == "roll":
            first_roll_required = bool(rec.get("first_roll_required", False))
            keep_indices = [int(x) for x in rec.get("keep_indices", [])]
            reroll_indices = [int(x) for x in rec.get("reroll_indices", [])]

            keep_mask = 0
            for idx in keep_indices:
                keep_mask |= 1 << (idx - 1)

            keep_dice_desc = [f"#{idx}={dice[idx - 1]}" for idx in keep_indices]
            reroll_dice_desc = [f"#{idx}={dice[idx - 1]}" for idx in reroll_indices]

            rec["action_id"] = int(keep_mask)
            rec["keep_mask"] = int(keep_mask)
            rec["keep_dice_desc"] = keep_dice_desc
            rec["reroll_dice_desc"] = reroll_dice_desc
            if first_roll_required:
                rec["dice"] = []
                rec["message"] = "First roll required: press roll."
            else:
                rec["dice"] = dice
                rec["message"] = "DP recommendation: reroll."
            return rec

        cidx = int(rec["category_index"])
        rec["action_id"] = int(ROLL_ACTIONS + cidx)
        rec["dice"] = dice
        rec["message"] = f"移댄뀒怨좊━ ?좏깮: {rec['category_ko']} ({rec['category_key']})"
        return rec
