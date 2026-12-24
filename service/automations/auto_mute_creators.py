"""service/automations/auto_mute_creators.py — Scheduled automation that scans
recent subscribers + inbox chats (default cap: 1000) and auto-mutes any detected
OnlyFans models/creators via Jev (profile info + page images + messages).
"""
from __future__ import annotations

import asyncio

import automation_executor as ax
import creator_mute
from automation_registry import register
from ._common import bool_knob


@register("auto_mute_creators")
async def run(account_id: str, payload: dict, *, run_id: int) -> dict:
    payload = payload or {}
    raw_limit = payload.get("limit")
    try:
        limit = int(raw_limit) if raw_limit is not None else creator_mute.DEFAULT_SUBS_CAP
    except (TypeError, ValueError):
        limit = creator_mute.DEFAULT_SUBS_CAP
    if limit <= 0:
        limit = creator_mute.DEFAULT_SUBS_CAP
    dry_run = bool_knob(payload, "dry_run", False)
    force_recheck = bool_knob(payload, "force_recheck", False)

    client = await asyncio.to_thread(ax._make_client, account_id)
    snap = await creator_mute.run_scan(
        account_id,
        client,
        limit=limit,
        dry_run=dry_run,
        force_recheck=force_recheck,
    )
    return {
        "limit": snap["limit"],
        "dry_run": snap["dry_run"],
        "status": snap["status"],
        "total_candidates": snap["total_candidates"],
        "checked": snap["checked"],
        "muted": snap["muted"],
        "would_mute": snap["would_mute"],
        "already_muted": snap["already_muted"],
        "kept": snap["kept"],
        "skipped_payer": snap["skipped_payer"],
        "skipped_override": snap["skipped_override"],
        "errors": snap["errors"],
        "jev_calls": snap["jev_calls"],
        "error": snap["error"],
    }
