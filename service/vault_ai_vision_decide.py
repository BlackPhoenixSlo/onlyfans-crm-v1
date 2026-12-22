from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from datetime import datetime
from typing import Any, Literal

from sqlalchemy import and_, func
from sqlalchemy.sql.elements import ColumnElement

import vault_ai_brief
import vault_describe_jev
import vault_jev_flags
import vault_jev_rules
from db.models import VaultItem

_FRAME_LADDER: tuple[tuple[int, int], ...] = (
    (30, 6),
    (180, 9),
)
_FRAME_LADDER_MAX = 12

ESCALATION_MODEL = "qwen3-vl-235b"
DEFAULT_DESCRIBE_MODEL = "qwen3-vl-30b"

JEV_KEY = vault_jev_rules.JEV_KEY
JEV_KINDS = vault_jev_rules.JEV_KINDS

FLAGS_BLOB_KEYS: tuple[str, ...] = (
    *vault_ai_brief.FLAG_KEYS,
    *vault_ai_brief.OVER_KEYS.values(),
    "_flags_v", "_flags_model", "_flags_frames", "_flags_arc",
    "_flags_status", "_flags_failed_at", "_flags_error",
)

DescribeMode = Literal["force", "restage", "undescribed"]
TERMINAL_STATUSES = frozenset({"refused", "blocked_drm", "gone"})
BLANK_FRAME = "blank_frame"

_BLANK_SAID = re.compile(
    r"\b(?:image|frame|picture|photo|screen)s?\b[^.]{0,30}?\b(?:is|are|was|appears?|looks?|seems?)\s+"
    r"(?:to be\s+)?(?:(?:entirely|completely|totally|fully|almost entirely|purely|uniformly|just|only)\s+"
    r"(?:solid\s+)?(?:black|dark|blank|empty|white)|solid black|blank|empty)\b",
    re.I,
)
_UNSEEN_SAID = re.compile(
    r"\bfabricat|\bno (?:discernible|visible) (?:person|subject|content)\b|\bcan(?:'t|not| not) (?:actually )?see\b",
    re.I,
)


def _frames_for_duration(seconds: int | None) -> int:
    s = int(seconds or 0)
    for limit, n in _FRAME_LADDER:
        if s < limit:
            return n
    return _FRAME_LADDER_MAX


def _parse_describe(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return {}


def next_attempt(model: str, refused_or_blank: bool) -> str | None:
    if not refused_or_blank:
        return None
    return None if model == ESCALATION_MODEL else ESCALATION_MODEL


def chain_from(model: str) -> tuple[str, ...]:
    out = [model]
    while (nxt := next_attempt(out[-1], True)) is not None:
        out.append(nxt)
    return tuple(out)


def blank_frame(text: str, answered: bool) -> bool:
    return bool(_BLANK_SAID.search(text or "")) or (not answered and bool(_UNSEEN_SAID.search(text or "")))


def is_terminal(describe_status: str | None, fields: Mapping[str, Any] | None) -> bool:
    if describe_status == "described":
        return False
    if describe_status in TERMINAL_STATUSES:
        return True
    return vault_jev_rules.retries_spent(dict(fields or {}))


def prompt_variant(prompt_version: Any) -> str:
    return "v1" if str(prompt_version) == "v1" else "v2"


def describe_answer(data: Mapping[str, Any]) -> dict[str, Any]:
    tier = data.get("explicitness")
    return {
        "description": str(data.get("description") or ""),
        "tags": [str(t).lower().strip() for t in (data.get("tags") or [])
                 if str(t).strip()][:12],
        "explicitness_tier": str(tier) if tier else None,
        "nsfw": bool(data.get("nsfw")) if data.get("nsfw") is not None else None,
        "sellable": bool(data.get("sellable")) if data.get("sellable") is not None else None,
    }


def with_jev(res: Mapping[str, Any], jev_res: Mapping[str, Any] | None) -> dict[str, Any]:
    out = dict(res)
    if not jev_res:
        return out
    jc = int(jev_res.get("cost_millicents") or 0)
    out["cost_millicents"] = int(out.get("cost_millicents") or 0) + jc
    out["jev_status"] = jev_res.get("status")
    out["jev_cost_millicents"] = jc
    if jev_res.get("lane5"):
        out["jev_lane5"] = jev_res["lane5"]
    if jev_res.get("notice"):
        out["notice"] = jev_res["notice"]
    return out


def carry_flags(dst: dict[str, Any], src: Mapping[str, Any], *,
                locked: Collection[str] = (), exact: bool) -> dict[str, Any]:
    for key in FLAGS_BLOB_KEYS:
        if key in locked:
            continue
        if key in src:
            dst[key] = src[key]
        elif exact:
            dst.pop(key, None)
    return dst


def flags_current(fields: Mapping[str, Any], version: int) -> bool:
    return (int(fields.get("_flags_v") or 0) >= version
            and vault_ai_brief.flags_known(dict(fields)))


def _apply_locked_fixes(out: dict[str, Any], overrides: Mapping[str, Any],
                        locked: Collection[str], fixable: Collection[str]) -> None:
    for key, val in overrides.items():
        if key not in locked or key not in fixable:
            continue
        if val is None:
            out.pop(key, None)
        else:
            out[key] = val


_COLUMN_LOCK = {
    "tip_vault_flag": "tip_vault_flag",
    "tags": "tags",
    "explicitness_tier": "explicitness_tier",
    "description": "description",
    "video_description": "description",
    "search_text": "search_text",
}


def _put_unlocked(vals: dict[str, Any], locked: Collection[str],
                  cols: Mapping[str, Any]) -> None:
    for col, v in cols.items():
        if _COLUMN_LOCK[col] not in locked:
            vals[col] = v


def describe_selection(
    account_id: str,
    mode: DescribeMode,
    pv: str,
    *,
    jev_enabled: bool = False,
) -> ColumnElement[bool]:
    base = and_(
        VaultItem.account_id == account_id,
        VaultItem.removed_at.is_(None),
        VaultItem.kind.in_(JEV_KINDS),
    )
    if mode == "force":
        return base
    if mode == "undescribed":
        return and_(base, VaultItem.describe_status.isnot("described"))
    if mode == "restage":
        ok = vault_jev_rules.json_or_empty(VaultItem.ai_fields_json)
        key = lambda path: func.coalesce(func.json_extract(ok, path), "")  # noqa: E731
        stale = (
            (VaultItem.describe_status != "described")
            | (VaultItem.describe_status.is_(None))
            | (VaultItem.ai_fields_json.is_(None))
            | (key("$._prompt_version") != pv)
        )
        if jev_enabled and pv == "v2":
            jev_fed = key(f"$.{vault_describe_jev.DESCRIBE_KEY}.path").in_(vault_describe_jev.JEV_FED)
            stale = stale | (VaultItem.kind.in_(JEV_KINDS) & ~jev_fed)
        return and_(base, stale)
    raise ValueError(f"unknown describe mode: {mode!r}")


def build_describe_update(
    is_video: bool,
    data: Mapping[str, Any],
    *,
    prev_ai: Mapping[str, Any],
    locked: Collection[str],
    overrides: Mapping[str, Any],
    used_model: str,
    n_frames: int,
    pv: str,
    fixable: Collection[str],
    call_id: int | None,
    now: datetime,
    keep_caption: bool = True,
    had_prose: bool = True,
) -> dict[str, Any]:
    ans = describe_answer(data)
    desc, tags, sellable = ans["description"], ans["tags"], ans["sellable"]
    v2_terms: list[str] = []
    for key in ("acts", "body_focus", "toys", "clothing_items", "beats"):
        v2_terms += [str(x) for x in (data.get(key) or []) if str(x).strip()]
    for key in ("clothing_state", "penetration", "position", "setting",
                "camera", "primary_folder"):
        if data.get(key):
            v2_terms.append(str(data[key]))
    keep_prior = keep_caption and (not had_prose or not desc.strip()) and bool(prev_ai.get("description"))
    eff_desc = str(prev_ai["description"]) if keep_prior else desc
    search_text = " ".join([eff_desc, *tags, *v2_terms]).lower()

    out: dict[str, Any] = {
        **data,
        "_prompt_version": prompt_variant(pv),
        "_frames": n_frames,
    }
    carry_flags(out, prev_ai, exact=False)
    jev = prev_ai.get(JEV_KEY)
    if jev is not None:
        out[JEV_KEY] = jev
    # Re-apply Jev flags after describe so literal clothing_items populate over_breasts/over_vulva/over_anus.
    if vault_jev_flags.reading(out.get(JEV_KEY)) is not None:
        out = vault_jev_flags.apply(out, out[JEV_KEY], locked)
    _apply_locked_fixes(out, overrides, locked, fixable)
    caption = "video_description" if is_video else "description"
    if keep_prior:
        out["description"] = prev_ai["description"]

    vals: dict[str, Any] = {
        "describe_status": "described",
        "describe_model": used_model,
        "describe_call_id": call_id,
        "describe_generated_at": now,
        "ai_fields_json": json.dumps(out, ensure_ascii=False, default=str),
        "frames_sampled": n_frames if is_video else None,
    }
    _put_unlocked(vals, locked, {
        "tip_vault_flag": sellable,
        "tags": json.dumps(tags),
        vault_jev_flags.TIER_COLUMN: vault_jev_flags.column_tier(out, ans["explicitness_tier"], locked),
        **({caption: desc} if (desc.strip() or not keep_caption) and not keep_prior else {}),
        "search_text": search_text,
    })
    return vals
