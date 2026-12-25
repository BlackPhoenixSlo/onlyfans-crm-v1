"""
_instant_hours.py — "Instant reply hours": the blocks of a creator's day in which
the AI answers a fan the way a person already holding the phone would.

A message that ARRIVES inside a block is read (200 wpm), thought about (1-3s) and
typed (38 wpm) straight away; the engine's own delays, breaks and sleep window do
not apply to it. Outside the blocks nothing changes. The same reading/typing model
drives the instant welcome in our sister relay, so both sides feel alike.

Arrival time decides, not send time: when a block opens, the messages waiting from
before it are NOT all answered in one rush. They stay on the ordinary lane.

Config lives in `account_ai_config.webhook_config_json`:
    "instant_hours": {"enabled": false, "blocks": [["HH:MM", "HH:MM"], ...]}
in the creator's own clock. No clock set means no instant hours — never UTC by
default, for the reason `rhythm.tz_offset_for` gives.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import select

from db.engine import get_session
from db.models import AccountAiConfig, Message, ScheduledJob
from automation_registry import kind_family

from . import rhythm
from ._common import (
    TURN_NEUTRAL_KINDS, hold_with_typing, test_mode, typing_delay_seconds,
)

log = logging.getLogger("of-relay.automation.instant_hours")

KINDS = frozenset({"ai_chatter", "welcome_chatter_for_info"})

# Three blocks with real gaps between them, at the hours fans write most.
DEFAULT_BLOCKS = [["10:00", "13:00"], ["17:00", "18:00"], ["22:00", "00:00"]]
MAX_BLOCKS = 8

READ_WPM = 200.0
READ_MAX_S = 30.0
THINK_S = (1.0, 3.0)
TYPE_WPM = 38.0
POLL_S = 2.0
FETCH_LIMIT = 20

# Fans send one thought as two or three messages. The job starts this long after
# the first so the burst is answered once; reading time absorbs the wait.
SETTLE_S = 3.0

# Older than this it is not an instant reply any more, just a late one — a backlog
# (relay was down, session was dead) drains at the ordinary human pace.
MAX_AGE_S = 600.0

# How far back a blast fired from the OF app is looked for. Its copies carry no
# marker on our side, only the same words on many threads.
_BLAST_LOOKBACK = timedelta(hours=48)

_HHMM = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


@dataclass(frozen=True)
class InstantHours:
    blocks: tuple[tuple[str, str], ...]
    tz_min: int

    def open_at(self, at: datetime | None) -> bool:
        if at is None:
            return False
        local = rhythm.local_now(at, self.tz_min)
        return any(rhythm.in_sleep_window(local, b) for b in self.blocks)

    def covers(self, arrived_at: datetime | None, now: datetime,
               *, grace_s: float = 0.0, tried_at: datetime | None = None) -> bool:
        """Is the message that arrived then owed an instant reply now? `grace_s`
        is backup mode's head start for human chatters: that wait is by design
        and must not age the message out. `tried_at` is when an instant job for him
        last finished: one that already had this message and did not answer it had a
        reason, so the ordinary lane takes over instead of paying to find out again."""
        return (arrived_at is not None
                and (now - arrived_at).total_seconds() <= MAX_AGE_S + grace_s
                and (tried_at is None or tried_at < arrived_at)
                and self.open_at(arrived_at))


def clean_blocks(raw) -> list[list[str]]:
    """Validated blocks in `HH:MM`. Raises ValueError with an operator-readable
    reason; the settings API shows it."""
    if not isinstance(raw, (list, tuple)):
        raise ValueError("blocks must be a list")
    if len(raw) > MAX_BLOCKS:
        raise ValueError(f"at most {MAX_BLOCKS} blocks")
    out: list[list[str]] = []
    for b in raw:
        if not isinstance(b, (list, tuple)) or len(b) != 2:
            raise ValueError("each block needs a start and an end")
        pair = []
        for t in b:
            m = _HHMM.match(str(t).strip())
            if not m:
                raise ValueError(f"{t!r} is not a time like 17:00")
            pair.append(f"{int(m[1]):02d}:{m[2]}")
        if pair[0] == pair[1]:
            raise ValueError("a block must end at a different time than it starts")
        out.append(pair)
    return out


def parse(webhook_config, tz_min: int | None) -> InstantHours | None:
    """The active hours, or None when off, empty, malformed or clockless."""
    if isinstance(webhook_config, str):
        try:
            webhook_config = json.loads(webhook_config)
        except ValueError:
            return None
    raw = webhook_config.get("instant_hours") if isinstance(webhook_config, dict) else None
    if tz_min is None or not isinstance(raw, dict) or not raw.get("enabled"):
        return None
    try:
        blocks = clean_blocks(raw.get("blocks") or [])
    except ValueError:
        log.warning("bad instant_hours blocks: %r", raw.get("blocks"))
        return None
    return InstantHours(tuple((a, b) for a, b in blocks), int(tz_min)) if blocks else None


def from_row(cfg: AccountAiConfig | None) -> InstantHours | None:
    if cfg is None or not cfg.webhook_config_json:
        return None
    return parse(cfg.webhook_config_json,
                 rhythm.tz_offset_for(cfg.timezone, cfg.utc_offset))


async def load(account_id: str) -> InstantHours | None:
    async with get_session() as s:
        return from_row(await s.get(AccountAiConfig, str(account_id)))


# ── Pace ─────────────────────────────────────────────────────────────

def quiet_seconds(his_text: str | None, arrived_at: datetime | None,
                  now: datetime, rng: random.Random) -> float:
    """What is left of reading and thinking. Counted from HIS message, so the
    seconds the model already spent drafting are part of it, not added to it."""
    if test_mode():
        return 0.0
    read = min(len((his_text or "").split()) / READ_WPM * 60.0, READ_MAX_S)
    spent = (now - arrived_at).total_seconds() if arrived_at else 0.0
    return max(0.0, read + rng.uniform(*THINK_S) - max(0.0, spent))


def typing_seconds(text: str) -> float:
    return 0.0 if test_mode() else typing_delay_seconds(text, TYPE_WPM)


async def hold(account_id: str, fan_id: int, *, quiet_s: float, typing_s: float,
               typing_indicator: bool, look: LastLook) -> str:
    """Wait like she is reading, then typing, and keep one eye on the thread.
    Returns "" when the bubble may go out, else why it must not."""
    steps: list[tuple[float, bool]] = []
    for phase_s, visible in ((quiet_s, False), (typing_s, typing_indicator)):
        left = float(phase_s)
        while left > 0:
            steps.append((min(POLL_S, left), visible))
            left -= POLL_S
    steps = steps or [(0.0, False)]
    for n, (step, visible) in enumerate(steps, 1):
        if n == len(steps):
            await look.fetch()
        await hold_with_typing(account_id, fan_id, step, typing_indicator=visible)
        if reason := await look():
            return reason
    return ""


# ── The last look ────────────────────────────────────────────────────

async def _is_app_blast(account_id: str, body: str | None) -> bool:
    """Did this untagged text go to many fans? Then it is a blast sent from the OF
    app and nobody has answered HIM."""
    from .ai_chatter import _BROADCAST_MIN_FANS, _broadcast_key
    key = _broadcast_key(body)
    if not key:
        return False
    async with get_session() as s:
        rows = (await s.execute(
            select(Message.fan_id, Message.body).where(
                Message.account_id == str(account_id),
                Message.direction == "out",
                Message.created_at >= datetime.utcnow() - _BLAST_LOOKBACK,
                Message.mass_run_id.is_(None),
                Message.automation_kind.is_(None),
            )
        )).all()
    memo: dict[str, str] = {}
    return len({f for f, b in rows if _broadcast_key(b, memo) == key}) >= _BROADCAST_MIN_FANS


class LastLook:
    """Is this turn still ours, asked again and again while she "types".

    Stricter than `ai_chatter._thread_moved_on` in one way: a message sent from the
    OF app carries no sender on our side, and here it counts as a chatter's answer
    unless it is a blast. That is safe only because a dropped instant turn is not
    lost — the ordinary sweep decides about him again within a minute.

    `mid_reply` narrows it once our first bubble is out: from there on only a human
    stepping in stops her. A fan answering bubble one does not cut the thought."""

    def __init__(self, client, account_id: str, fan_id: int,
                 inbound_at: datetime | None, *, ignore_welcome: bool = False):
        self.client = client
        self.account_id, self.fan_id = str(account_id), int(fan_id)
        self.inbound_at = inbound_at
        self.neutral = TURN_NEUTRAL_KINDS | ({"welcome"} if ignore_welcome else frozenset())
        self.mid_reply = False
        self.own_ids: set[int] = set()
        self._blast_ids: set[int] = set()

    def sent(self, message_id: int | None) -> None:
        self.mid_reply = True
        if message_id:
            self.own_ids.add(int(message_id))

    async def fetch(self) -> None:
        """Store what a chatter just sent him from the OF app or another tool.

        OF pushes us no event for those, so the scrape brings them in minutes later —
        after an instant reply has gone out on top of them. Stored, not only noticed:
        the ordinary sweep decides about him next and must see the same thread. Blasts
        (`isFromQueue`) are left to the scrape. A failed read never holds a reply."""
        if self.inbound_at is None:
            return
        import automation_executor as ax
        try:
            data = await asyncio.to_thread(
                lambda: self.client.get_messages(self.fan_id, limit=FETCH_LIMIT))
            own = str(self.client.user_id)
            theirs = {
                int(m["id"]): m for m in (data.get("list") or [])
                if m.get("id") and not m.get("isFromQueue")
                and str((m.get("fromUser") or {}).get("id")) == own
                and (at := ax._parse_iso(m.get("createdAt"))) and at > self.inbound_at
            }
            if not theirs:
                return
            async with get_session() as s:
                known = set((await s.execute(select(Message.message_id).where(
                    Message.account_id == self.account_id,
                    Message.fan_id == self.fan_id,
                    Message.message_id.in_(theirs)))).scalars())
                for mid in theirs.keys() - known - self.own_ids:
                    await ax._upsert_message(
                        s, self.account_id, self.fan_id, own, theirs[mid])
        except Exception:
            log.warning("instant last look: live read failed account=%s fan=%s",
                        self.account_id, self.fan_id, exc_info=True)

    async def __call__(self) -> str:
        if self.inbound_at is None:
            return ""
        from .ai_chatter import _automation_emp_id, _is_named_chatter_send
        async with get_session() as s:
            rows = (await s.execute(
                select(Message.message_id, Message.direction, Message.body,
                       Message.automation_kind, Message.mass_run_id,
                       Message.sent_by_employee_id).where(
                    Message.account_id == self.account_id,
                    Message.fan_id == self.fan_id,
                    Message.created_at > self.inbound_at,
                    Message.is_unsent.is_(False),
                )
            )).all()
        if not rows:
            return ""
        if not self.mid_reply and any(r.direction == "in" for r in rows):
            return "fan_spoke_again"
        emp = await _automation_emp_id()
        for r in rows:
            if (r.direction != "out" or r.mass_run_id is not None
                    or r.message_id in self.own_ids or r.message_id in self._blast_ids):
                continue
            if r.automation_kind is not None:
                if not self.mid_reply and r.automation_kind not in self.neutral:
                    return "already_answered"
                continue
            if _is_named_chatter_send(None, None, r.sent_by_employee_id,
                                      automation_emp_id=emp):
                return "already_answered"
            if r.sent_by_employee_id is not None:
                continue  # our own untagged send, not a person
            if await _is_app_blast(self.account_id, r.body):
                self._blast_ids.add(r.message_id)
                continue
            return "already_answered"
        return ""


# ── The queue ────────────────────────────────────────────────────────
# `"instant": true` in a job's payload puts it on the executor's instant lane.

async def _jobs(account_id: str, kind: str, statuses: tuple[str, ...],
                since: timedelta) -> dict[int, datetime]:
    """Fan -> when his newest instant job in one of these states was queued."""
    from automation_executor import INSTANT_LIKE
    async with get_session() as s:
        rows = (await s.execute(
            select(ScheduledJob.payload_json, ScheduledJob.created_at).where(
                ScheduledJob.account_id == str(account_id),
                ScheduledJob.kind.in_(kind_family(kind)),
                ScheduledJob.status.in_(statuses),
                ScheduledJob.run_at >= datetime.utcnow() - since,
                ScheduledJob.payload_json.like(INSTANT_LIKE),
            ).order_by(ScheduledJob.created_at)
        )).all()
    return {int(f): at for pj, at in rows for f in json.loads(pj)["only_fan_ids"]}


async def tried(account_id: str, kind: str) -> dict[int, datetime]:
    """Fan -> when his last finished instant job was queued (see `covers`)."""
    return await _jobs(account_id, kind, ("done", "error"), timedelta(hours=2))


async def hand_off(account_id: str, kind: str, fan_ids: list[int],
                   payload: dict | None = None) -> int:
    """A full sweep found fans who are owed an instant reply: give each their own
    job instead of answering them one after another. Returns how many were new."""
    if not fan_ids:
        return 0
    import automation_executor as ax
    busy = await _jobs(account_id, kind, ("pending", "running"), timedelta(days=1))
    fresh = [int(f) for f in fan_ids if int(f) not in busy]
    for f in fresh:
        await ax.enqueue_job(account_id, kind, payload={
            **(payload or {}), "only_fan_ids": [f], "instant": True})
    if fresh:
        ax.wake_supervisor()
    return len(fresh)
