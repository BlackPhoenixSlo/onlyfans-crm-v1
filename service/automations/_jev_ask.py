from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

import httpx

import llm_client
import llm_providers
from ._funnel_routing import strip_html

log = logging.getLogger("of-relay.automation.jev_ask")

MODEL = "jev-1.14.0"
SYSTEM_ONE_PATH = "/v1/systemone"
TIMEOUT_S = 4.0
DEFAULT_THRESHOLD = 0.65

_THRESHOLDS: dict[str, float] = {
    "wants_content": DEFAULT_THRESHOLD,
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
                "a surprise); he complains he cannot see her naked or that her feed or page "
                "shows nothing nude; or he begs or says please right after `her_last_line` "
                "or `thread` shows she held back or teased showing him something"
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
                "He says yes, send it, he wants it, he will unlock or buy it, asks her to "
                "show him what she teased, or says he already unlocked it"
            ),
            "false": (
                "He turns it down, ignores it and talks about something else, or only asks "
                "what it is"
            ),
        },
    },
}

_CACHE_MAX = 512
_CACHE_TTL_S = 1800.0
_WARN_COOLDOWN_S = 300.0
_THREAD_MAX = 10

_HINT_LABELS: dict[str, str] = {
    "jev:wants_content": "he subtly asked or hinted to see/get your content or body",
    "jev:price": "he asked about a price or what content costs",
    "jev:says_yes_to_offer": "he accepted or said yes to what you offered or teased",
}


def prompt_hint(via: str | None) -> str:
    """Advisory note injected into the chat LLM's user turn when Jev spots buying intent."""
    if not via:
        return ""
    why = _HINT_LABELS.get(str(via), "he showed buying intent")
    return (
        f"BUY INTENT HINT (Jev): {why}. "
        "YOU decide what fits the moment: if you want to sell him a matching vault PPV "
        "with this reply, end with `SELL: yes` on its own final line (do NOT mention "
        "prices or media counts — the PPV attaches separately); if it is better to tease, "
        "chat, or hold off right now, reply normally without `SELL: yes`."
    )

_turn_cache: OrderedDict[tuple[str, int, str], tuple[float, "JevAskResult"]] = OrderedDict()
_warn_last: dict[tuple[str, str], float] = {}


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


def _clean(text: str | None, limit: int = 400) -> str:
    return " ".join(strip_html(str(text or "")).split())[:limit]


def _warn_throttled(account_id: str, kind: str, msg: str, *args: Any) -> None:
    now = time.monotonic()
    k = (str(account_id), kind)
    if now - _warn_last.get(k, 0.0) >= _WARN_COOLDOWN_S:
        _warn_last[k] = now
        log.warning(msg, *args)


def build_state(
    fan_text: str | None,
    history: Iterable[Any] | None = None,
    *,
    pending_offer: str | None = None,
) -> dict[str, Any]:
    """Build the minimal Jev System One state from a fan's message + recent thread."""
    fan_clean = _clean(fan_text, 500)
    thread_rows: list[dict[str, str]] = []
    her_last = "none"
    for entry in list(history or [])[-_THREAD_MAX:]:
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
        is_her = direction.lower() in ("out", "her")
        if is_her:
            her_last = body
        thread_rows.append({"from": "her" if is_her else "fan", "text": body})
    return {
        "fan_new_messages": [fan_clean] if fan_clean else [],
        "thread": thread_rows,
        "her_last_line": her_last,
        "pending_offer": _clean(pending_offer, 200) or "none",
    }


def _pick_hit(scores: dict[str, float], threshold: float) -> str | None:
    bars = {
        "wants_content": max(0.50, min(0.95, float(threshold))),
        "price": _THRESHOLDS["price"],
        "says_yes_to_offer": _THRESHOLDS["says_yes_to_offer"],
    }
    best_q: str | None = None
    best_p = -1.0
    for qid in ("wants_content", "price", "says_yes_to_offer"):
        p = float(scores.get(qid, 0.0))
        if p >= bars[qid] and p > best_p:
            best_q = qid
            best_p = p
    return best_q


async def _post_system_one(
    api_key: str,
    base_url: str,
    state: dict[str, Any],
    *,
    model: str = MODEL,
    timeout_s: float = TIMEOUT_S,
) -> tuple[dict[str, float], int]:
    url = f"{base_url.rstrip('/')}{SYSTEM_ONE_PATH}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload = {"model": model, "state": state, "questions": _QUESTIONS}
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        resp = None
        for attempt in range(2):
            try:
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
                break
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
                raise
    ms = int((time.perf_counter() - t0) * 1000)
    if resp is None:
        raise RuntimeError("no response from TypeSafe")
    if resp.status_code >= 400:
        raise llm_client.LLMHTTPError(
            f"typesafe HTTP {resp.status_code}: {resp.text[:180]}",
            status=resp.status_code,
        )
    data = resp.json()
    answers = data.get("answers") or {}
    scores: dict[str, float] = {}
    for qid in _QUESTIONS:
        raw = answers.get(qid)
        if isinstance(raw, dict) and raw.get("noul") is not None:
            p = float(raw["noul"])
            if 0.0 <= p <= 1.0:
                scores[qid] = p
    return scores, ms


async def check(
    account_id: str,
    fan_id: int,
    fan_text: str | None,
    history: Iterable[Any] | None = None,
    *,
    at: datetime | None = None,
    pending_offer: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    use_cache: bool = True,
) -> JevAskResult:
    """Ask Jev (`jev-1.14.0`) whether this fan is asking or hinting for content/price/yes.

    Never raises: missing key, 402 billing exhaustion, or transport failure degrades
    to `JevAskResult(hit=False, error=...)` so normal chat and other detectors keep running.
    """
    clean_text = _clean(fan_text, 500)
    if not clean_text:
        return JevAskResult(hit=False)

    aid = str(account_id)
    fid = int(fan_id)
    tkey = (
        f"{at.isoformat(timespec='seconds')}|{clean_text[:120]}"
        if at is not None else clean_text[:200]
    )
    ckey = (aid, fid, tkey)
    now = time.monotonic()
    if use_cache:
        cached = _turn_cache.get(ckey)
        if cached is not None and now - cached[0] < _CACHE_TTL_S:
            _turn_cache.move_to_end(ckey)
            return cached[1]

    prov = llm_providers.PROVIDERS.get("typesafe")
    if prov is None:
        return JevAskResult(hit=False, error="provider_unconfigured")
    try:
        api_key = await llm_client._tenant_api_key(aid, prov, purpose="jev_ask")
    except Exception as e:
        _warn_throttled(aid, "no_key", "jev_ask skipped account=%s: %s", aid, e)
        return JevAskResult(hit=False, error=f"no_key:{e}")

    st = build_state(clean_text, history, pending_offer=pending_offer)
    try:
        scores, ms = await _post_system_one(api_key, prov.base_url, st)
    except llm_client.LLMHTTPError as e:
        kind = f"http_{e.status}"
        _warn_throttled(aid, kind, "jev_ask failed account=%s fan=%s: %s", aid, fid, e)
        return JevAskResult(hit=False, error=str(e)[:200])
    except Exception as e:
        _warn_throttled(aid, "err", "jev_ask error account=%s fan=%s: %s", aid, fid, e)
        return JevAskResult(hit=False, error=f"{type(e).__name__}: {e}"[:200])

    via = _pick_hit(scores, threshold)
    res = JevAskResult(hit=via is not None, via=via, scores=scores, ms=ms)
    if use_cache:
        _turn_cache[ckey] = (now, res)
        _turn_cache.move_to_end(ckey)
        while len(_turn_cache) > _CACHE_MAX:
            _turn_cache.popitem(last=False)
    if res.hit:
        log.info(
            "jev_ask HIT account=%s fan=%s via=%s scores=%s ms=%d",
            aid, fid, res.via, {k: round(v, 3) for k, v in scores.items()}, ms,
        )
    return res
