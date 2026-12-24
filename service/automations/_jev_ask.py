from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

import llm_client
import llm_external
from ._funnel_routing import strip_html

log = logging.getLogger("of-relay.automation.jev_ask")

MODEL = "jev-1.14.0"
SYSTEM_ONE_PATH = "/v1/systemone"
TIMEOUT_S = 4.0
DEFAULT_THRESHOLD = 0.65

_FIXED_THRESHOLDS: dict[str, float] = {
    "price": 0.70,
    "says_yes_to_offer": 0.70,
}

# Only the three buy/image-ask questions from _router_jev (TEST_IMPLIED wording
# for wants_content so vague/implied asks and hints after a tease fire too).
_QUESTIONS: dict[str, dict[str, Any]] = {
    "wants_content": {
        "type": "noul",
        "instructions": (
            "In `fan_new_messages`, does the fan say he wants to see or get her "
            "photos, videos or body now? Read his lines with `her_last_line` and `thread`."
        ),
        "criteria": {
            "true": (
                "He says show me, send me, let me see, can I see, I want to see your body "
                "or a part of it, or asks where her content is or how to unlock it; he asks "
                "her to send him something even if vague (send me something, something fun, "
                "a surprise, clues/proof of her body); he asks what she is wearing right now "
                "or complains she never sends him anything or nothing nude; he brings up a "
                "specific video/photo he wants; or he begs, hints, or says please right after "
                "`her_last_line` or `thread` shows she held back or teased showing him something"
            ),
            "false": (
                "He only compliments her, says what he would do to her, says he is looking "
                "at or likes her posts, feed or body, asks what kind of content she makes, "
                "offers to send her his own pics, or says please about something other than "
                "seeing her"
            ),
        },
    },
    "price": {
        "type": "noul",
        "instructions": "Does the fan ask about a price, or what something costs?",
        "criteria": {
            "true": "He asks how much, what it costs, the price, or what he would pay for something",
            "false": "He says nothing about prices or paying",
        },
    },
    "says_yes_to_offer": {
        "type": "noul",
        "instructions": (
            "In `fan_new_messages`, does the fan accept what she offers or teases in "
            "`pending_offer` or `her_last_line`?"
        ),
        "criteria": {
            "true": (
                "He says yes, sure, send it, he wants it, he will unlock or buy it, asks her "
                "to show him or give clues/hints about what she teased, sends a heart/like "
                "reaction (e.g. '[he liked your last message ❤️]') ONLY when `her_last_line` "
                "explicitly offered or asked if she should tease/show him more, follows up "
                "eagerly ('?', 'well?') after a sexual tease, or says he already unlocked it"
            ),
            "false": (
                "He turns it down, ignores it and talks about something else, only asks "
                "what it is, or reacts/likes a normal casual message (greetings, gym, "
                "goodnight, small talk) where `her_last_line` did NOT offer or tease showing "
                "him anything"
            ),
        },
    },
}

_CACHE_MAX = 512
_CACHE_TTL_S = 1800.0
_WARN_COOLDOWN_S = 300.0
_WARN_MAX = 256
_BACKOFF_S = 60.0
_BACKOFF_MAX = 128
_THREAD_MAX = 10
_BURST_MAX = 5

_HINT_LABELS: dict[str, str] = {
    "wants_content": "he subtly asked or hinted to see/get your content or body",
    "price": "he asked about a price or what content costs",
    "says_yes_to_offer": "he accepted or said yes to what you offered or teased",
}


def prompt_hint(via: str | None) -> str:
    """Self-contained user-turn note injected when Jev spots buying intent.

    Lives strictly in the user message so the account-wide system prompt stays
    prefix-cache stable across turns.
    """
    if not via:
        return ""
    key = str(via).removeprefix("jev:")
    why = _HINT_LABELS.get(key, "he showed buying intent")
    return (
        f"BUY INTENT HINT (Jev): {why}.\n"
        "A matching vault PPV can attach automatically to this reply. "
        "Unless it is clearly the wrong moment to sell (he is upset, venting, or not buying), "
        "write your normal reply and end on a new final line with ONLY:\n"
        "SELL: yes\n"
        "(Never mention prices or pic counts. Omit SELL: yes only if you decide to hold off.)"
    )


# Cache stores raw numeric scores so threshold changes take effect immediately.
_turn_cache: OrderedDict[tuple[str, int, str], tuple[float, dict[str, float], int]] = OrderedDict()
_warn_last: OrderedDict[tuple[str, str], float] = OrderedDict()
_backoff_until: OrderedDict[str, float] = OrderedDict()


@dataclass(frozen=True)
class JevAskResult:
    hit: bool
    via: str | None = None
    scores: dict[str, float] | None = None
    ms: int = 0
    error: str | None = None


def clear_cache() -> None:
    _turn_cache.clear()
    _warn_last.clear()
    _backoff_until.clear()


def _clean(text: str | None, limit: int = 400) -> str:
    return " ".join(strip_html(str(text or "")).split())[:limit]


def _bounded_set(d: OrderedDict, key: Any, val: Any, limit: int) -> None:
    d[key] = val
    d.move_to_end(key)
    while len(d) > limit:
        d.popitem(last=False)


def _warn_throttled(account_id: str, kind: str, msg: str, *args: Any) -> None:
    now = time.monotonic()
    k = (str(account_id), kind)
    last = _warn_last.get(k)
    if last is None or now - last >= _WARN_COOLDOWN_S:
        _bounded_set(_warn_last, k, now, _WARN_MAX)
        log.warning(msg, *args)


def _set_backoff(account_id: str) -> None:
    _bounded_set(_backoff_until, str(account_id), time.monotonic() + _BACKOFF_S, _BACKOFF_MAX)


def build_state(
    fan_text: str | None,
    history: Iterable[Any] | None = None,
    *,
    pending_offer: str | None = None,
) -> dict[str, Any]:
    """Build the minimal Jev System One state from the fan's unanswered burst + recent thread."""
    fan_clean = _clean(fan_text, 500)
    parsed: list[tuple[bool, str]] = []
    for entry in list(history or []):
        if isinstance(entry, tuple) and len(entry) >= 2:
            direction, body = str(entry[0] or ""), _clean(entry[1], 300)
        elif isinstance(entry, dict):
            direction = str(entry.get("direction") or entry.get("from") or "")
            body = _clean(entry.get("body") or entry.get("text"), 300)
        else:
            direction = str(getattr(entry, "direction", "") or "")
            body = _clean(getattr(entry, "body", ""), 300)
        if not body:
            continue
        parsed.append((direction.lower() in ("out", "her"), body))

    # Drop trailing outbound rows that landed after his latest inbound (e.g. mass
    # broadcasts) so her_last_line stays what he actually replied to.
    last_fan_idx = max((i for i, (is_her, _) in enumerate(parsed) if not is_her), default=None)
    if last_fan_idx is not None:
        parsed = parsed[:last_fan_idx + 1]

    window = parsed[-_THREAD_MAX:]
    thread_rows = [{"from": "her" if is_her else "fan", "text": body} for is_her, body in window]
    her_last = next((body for is_her, body in reversed(window) if is_her), "none")

    burst: list[str] = []
    if last_fan_idx is not None:
        for is_her, body in reversed(window):
            if is_her:
                break
            burst.append(body)
        burst.reverse()
        burst = burst[-_BURST_MAX:]
    if fan_clean:
        if not burst:
            burst = [fan_clean]
        elif burst[-1] != fan_clean and not fan_clean.startswith(burst[-1]):
            burst = (burst + [fan_clean])[-_BURST_MAX:]

    return {
        "fan_new_messages": burst,
        "thread": thread_rows,
        "her_last_line": her_last,
        "pending_offer": _clean(pending_offer, 200) or "none",
    }


def _pick_hit(scores: dict[str, float], threshold: float) -> str | None:
    bars = {
        "wants_content": max(0.50, min(0.95, float(threshold))),
        **_FIXED_THRESHOLDS,
    }
    best_q: str | None = None
    best_p = -1.0
    for qid in ("wants_content", "price", "says_yes_to_offer"):
        p = float(scores.get(qid, 0.0))
        if p >= bars[qid] and p > best_p:
            best_q = qid
            best_p = p
    return best_q


def _parse_scores(data: dict[str, Any]) -> dict[str, float]:
    """Validate that every question returned a real numeric probability in [0, 1]."""
    answers = data.get("answers")
    if not isinstance(answers, dict):
        raise ValueError("missing answers object")
    scores: dict[str, float] = {}
    for qid in _QUESTIONS:
        raw = answers.get(qid)
        if not isinstance(raw, dict):
            raise ValueError(f"missing answer for {qid}")
        val = raw.get("noul")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"non-numeric noul for {qid}: {val!r}")
        p = float(val)
        if not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise ValueError(f"out-of-range noul for {qid}: {p!r}")
        scores[qid] = p
    return scores


async def _post_system_one(
    account_id: str,
    fan_id: int,
    state: dict[str, Any],
) -> tuple[dict[str, float], int]:
    payload = {"model": MODEL, "state": state, "questions": _QUESTIONS}
    data, ms = await llm_external.post_external_json(
        provider="typesafe",
        path=SYSTEM_ONE_PATH,
        payload=payload,
        purpose="jev_ask",
        account_id=str(account_id),
        fan_id=int(fan_id),
        model=MODEL,
        timeout_s=TIMEOUT_S,
        max_attempts=2,
        est_millicents=20,
    )
    return _parse_scores(data), ms


def _state_cache_key(state: dict[str, Any], at: datetime | None) -> str:
    blob = json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]
    if at is not None:
        return f"{at.isoformat(timespec='seconds')}|{digest}"
    return digest


async def check(
    account_id: str,
    fan_id: int,
    fan_text: str | None,
    history: Iterable[Any] | None = None,
    *,
    at: datetime | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    use_cache: bool = True,
) -> JevAskResult:
    """Ask Jev (`jev-1.14.0`) whether this fan is asking or hinting for content/price/yes.

    Never raises: missing key, cap, 402 billing exhaustion, malformed answers, or
    transport failure degrades to `JevAskResult(hit=False, error=...)`.
    """
    clean_text = _clean(fan_text, 500)
    if not clean_text:
        return JevAskResult(hit=False)

    aid = str(account_id)
    fid = int(fan_id)
    st = build_state(clean_text, history)
    ckey = (aid, fid, _state_cache_key(st, at))
    now = time.monotonic()
    if use_cache:
        cached = _turn_cache.get(ckey)
        if cached is not None and now - cached[0] < _CACHE_TTL_S:
            _turn_cache.move_to_end(ckey)
            scores, ms = cached[1], cached[2]
            via = _pick_hit(scores, threshold)
            return JevAskResult(hit=via is not None, via=via, scores=scores, ms=ms)

    until = _backoff_until.get(aid)
    if until is not None and now < until:
        return JevAskResult(hit=False, error="backoff")

    try:
        scores, ms = await _post_system_one(aid, fid, st)
    except llm_client.LLMConfigError as e:
        _warn_throttled(aid, "no_key", "jev_ask skipped account=%s: %s", aid, e)
        _set_backoff(aid)
        return JevAskResult(hit=False, error=f"no_key:{e}")
    except llm_client.LLMCapExceeded as e:
        _warn_throttled(aid, "cap", "jev_ask cap reached account=%s: %s", aid, e)
        _set_backoff(aid)
        return JevAskResult(hit=False, error="cap_exceeded")
    except llm_client.LLMHTTPError as e:
        kind = f"http_{e.status}"
        _warn_throttled(aid, kind, "jev_ask failed account=%s fan=%s: %s", aid, fid, e)
        _set_backoff(aid)
        return JevAskResult(hit=False, error=str(e)[:200])
    except ValueError as e:
        _warn_throttled(aid, "malformed", "jev_ask malformed response account=%s fan=%s: %s", aid, fid, e)
        return JevAskResult(hit=False, error=f"malformed:{e}"[:200])
    except Exception as e:
        _warn_throttled(aid, "err", "jev_ask error account=%s fan=%s: %s", aid, fid, e)
        _set_backoff(aid)
        return JevAskResult(hit=False, error=f"{type(e).__name__}: {e}"[:200])

    if use_cache:
        _bounded_set(_turn_cache, ckey, (now, scores, ms), _CACHE_MAX)

    via = _pick_hit(scores, threshold)
    res = JevAskResult(hit=via is not None, via=via, scores=scores, ms=ms)
    if res.hit:
        log.info(
            "jev_ask HIT account=%s fan=%s via=%s scores=%s ms=%d",
            aid, fid, res.via, {k: round(v, 3) for k, v in scores.items()}, ms,
        )
    return res
