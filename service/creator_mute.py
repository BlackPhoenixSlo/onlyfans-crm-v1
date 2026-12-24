"""service/creator_mute.py — Detect & auto-mute OnlyFans models/creators using
profile info, page images (avatar + header banner), and chat messages via Jev
(`jev-1.14.0` on TypeSafe `/v1/systemone`).

Why: peer creators/models subscribe to free pages or message our accounts to
blast promos/S4S/PPVs. OF's `subscribedBy` flag is unreliable (real fans we
follow back carry it; models who subscribe to us get `subscribedOn=True` →
`source='fan'`). Evaluating profile metadata + avatar/header images + recent
inbound messages with Jev catches free-page models, promo accounts, and plain-
text creator pitches while protecting paying fans and operator unmute overrides.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable

import httpx
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

import llm_client
import llm_providers
import relay_cache
from automations._common import (
    MUTED_CREATOR_REASON,
    OF_RESTRICTED_REASON,
    mark_muted_creator_skip,
)
from db.engine import get_session
from db.models import Fan, Message, SkipList

log = logging.getLogger("of-relay.creator_mute")

DEFAULT_SUBS_CAP = 1000
MAX_SUBS_CAP = 5000
SUBS_PAGE_SIZE = 20
CHAT_META_CAP = 200
MAX_MESSAGES_FOR_JEV = 8

MODEL = "jev-1.14.0"
PROVIDER = "typesafe"
SYSTEM_ONE_PATH = "/v1/systemone"
PURPOSE = "creator_mute"
JEV_HEADERS = {"TypeSafe-Danger-Zone-Images": "true"}
JEV_TIMEOUT_S = 20.0
JEV_MAX_RETRIES = 1
MILLICENTS_PER_INPUT_TOKEN = 0.042 / 1e6 * 100 * 100
RESERVE_TOKENS = 4000

IMG_EDGE = 768
IMG_MIN_EDGE = 280
IMG_MAX_EDGE = 1568
IMG_QUALITY = 85
IMG_TIMEOUT_S = 8.0
IMG_MAX_BYTES = 8 * 1024 * 1024

JEV_CONCURRENCY = 4
OF_PACE_S = 0.08
RECHECK_TTL_DAYS = 7
JOB_MAX_ITEMS = 1500
JOB_RETAIN_COUNT = 24

_PROMO_HTML_RE = re.compile(r"m-editor-|onlyfans\.com/|<strong>|<em>", re.I)
_PROMO_STRONG_HTML_RE = re.compile(r"m-editor-|onlyfans\.com/", re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

# Conservative fallback regex only used when Jev is unavailable (no key / 402 / cap).
_FALLBACK_BIO_MODEL_RE = re.compile(
    r"\b(?:onlyfans\.com|free\s+page|vip\s+page|my\s+vip|custom\s+vid|customs?\s+open|"
    r"sexting\s+sessions?|dick\s+rat(?:e|ing)s?|ppv|s4s|shoutout|promo\s+page|"
    r"top\s+\d+(?:\.\d+)?%|link\s+in\s+bio|dm\s+for\s+(?:promo|collab|custom|menu)|"
    r"all\s+my\s+links|subscribe\s+for|unlock\s+my|b/g|g/g|solo\s+content)\b",
    re.I,
)
_FALLBACK_MSG_PROMO_RE = re.compile(
    r"\b(?:unlock\s+this|my\s+(?:free|vip)\s+page|subscribe\s+to\s+my|"
    r"claim\s+my\s+last|sexting\s+session|flash\s+sale|bundle\s+deal|"
    r"s4s|free\s+promotion|check\s+out\s+my\s+page|my\s+new\s+boobs|"
    r"titties\s+tuesday|spin\s+the\s+wheel)\b|onlyfans\.com/",
    re.I,
)

_IMAGE_REJECT_SNIPPET = "cannot be processed"

_BASE_QUESTIONS: dict[str, dict[str, Any]] = {
    "is_of_model_or_creator": {
        "type": "noul",
        "instructions": (
            "Based on `profile`, `messages`, and any profile images (`profile_avatar`, "
            "`profile_header`) provided, is this OnlyFans account a content creator, "
            "adult model, or promo/agency page rather than an ordinary fan/subscriber?"
        ),
        "criteria": {
            "true": (
                "An OnlyFans model, adult content creator, spicy performer, or creator promo/S4S/"
                "agency page. Evidence includes creator/model branding or display name ('DM me', "
                "'VIP', 'free page', 'promo', 'creators', model persona), bio advertising content/"
                "customs/VIP/sexting/links/menus/S4S/top %, active creator posts/photos/videos/"
                "likes/stories/performer flags, glamour/lingerie/nude/promotional/watermarked "
                "avatar or header banner images, or messages pitching their own content, body, "
                "PPVs, free page, VIP, shoutouts, sales, or collabs."
            ),
            "false": (
                "An ordinary fan/subscriber who consumes content rather than running a model/"
                "creator page: plain fan username (often u12345678 or a guy's handle), 0 or "
                "few posts, empty or personal fan bio (e.g. 'here to explore my kinks', "
                "'California dude', 'just chilling', 'don't know what to say'), ordinary "
                "personal/casual avatar (or no images), and fan-like messages (flirting with "
                "our model, complimenting her, asking about her, chatting as a customer). "
                "IMPORTANT: On OnlyFans, ordinary fans frequently carry is_verified=true, "
                "is_performer=true, is_real_performer=true, or can_earn=true even with 0-3 "
                "posts and no storefront — those OF flags ALONE are NOT evidence of a model; "
                "only answer true if their bio, active posts, page images, or messages clearly "
                "show them presenting or promoting as a creator/model/agency."
            ),
        },
    },
    "is_promo_or_creator_pitch": {
        "type": "noul",
        "instructions": (
            "Looking at `messages` and `profile`, is this account sending creator promo blasts, "
            "advertising an OnlyFans page/VIP/PPV/S4S, or messaging like a creator pitching to fans?"
        ),
        "criteria": {
            "true": (
                "Messages advertise a page, free link, VIP, PPV, bundle, sale, wheel/game, "
                "sexting session, S4S/promo/collab, promote another creator, or read like a "
                "mass creator blast ('unlock this', 'check my page', 'free right now', etc.)."
            ),
            "false": (
                "No messages exist, or messages read like a normal fan chatting with a model "
                "(greetings, compliments, answering her questions, flirting as a customer)."
            ),
        },
    },
    "looks_like_model_page_image": {
        "type": "noul",
        "instructions": (
            "Looking at `profile_avatar` and `profile_header`, do the page images look like an "
            "OnlyFans model/creator storefront (glamour/lingerie/sexy/nude modeling shoot, "
            "promo banner with text/VIP/subscribe graphics, creator watermark, or staged creator photos)?"
        ),
        "criteria": {
            "true": (
                "At least one image clearly looks like an OnlyFans model/creator storefront: "
                "sexy/lingerie/nude/boudoir/glamour modeling photo, promotional banner with "
                "text/links/VIP/subscribe callouts, creator watermark, or staged promo shoot."
            ),
            "false": (
                "Images look like an ordinary fan or non-creator (casual guy selfie, car, pet, "
                "landscape, meme, sports, generic/blank picture, or everyday non-promotional snap)."
            ),
        },
    },
}


def _strip_html(text: str | None) -> str:
    if not text:
        return ""
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", str(text))).strip()


def _num_price(val: Any) -> float:
    if isinstance(val, bool) or val is None:
        return 0.0
    try:
        f = float(val)
        return f if math.isfinite(f) and f > 0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def _int_val(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return 0


def _of_spent_cents(user: dict[str, Any]) -> int:
    """Extract fan spend reported on OF's `subscribedOnData` (cents), if present."""
    sod = user.get("subscribedOnData")
    if not isinstance(sod, dict):
        return 0
    best = 0.0
    for k in ("totalSumm", "subscribesSumm", "tipsSumm", "messagesSumm", "postsSumm"):
        v = _num_price(sod.get(k))
        if v > best:
            best = v
    return int(round(best * 100))


def _avatar_url(user: dict[str, Any]) -> str | None:
    thumbs = user.get("avatarThumbs") if isinstance(user.get("avatarThumbs"), dict) else {}
    raw = user.get("avatar") or thumbs.get("c144") or thumbs.get("c50")
    if isinstance(raw, str) and raw.startswith(("http://", "https://")):
        return raw
    return None


def _header_url(user: dict[str, Any]) -> str | None:
    thumbs = user.get("headerThumbs") if isinstance(user.get("headerThumbs"), dict) else {}
    raw = user.get("header") or thumbs.get("w760") or thumbs.get("w480")
    if isinstance(raw, str) and raw.startswith(("http://", "https://")):
        return raw
    return None


def _has_full_profile(user: dict[str, Any]) -> bool:
    """True when an OF user dict already carries profile-page fields (e.g. from
    `/subscriptions/subscribers` or `get_user`) rather than a thin `/chats` stub."""
    if not isinstance(user, dict) or not user:
        return False
    return (
        ("postsCount" in user or "mediasCount" in user)
        and ("subscribePrice" in user or "isPerformer" in user or "canEarn" in user)
        and ("about" in user or "header" in user or "headerThumbs" in user)
    )


def build_profile_summary(user: dict[str, Any], *, source: str = "onlyfans") -> dict[str, Any]:
    return {
        "name": str(user.get("name") or "")[:120],
        "username": str(user.get("username") or "")[:80],
        "bio": _strip_html(user.get("about"))[:600],
        "location": str(user.get("location") or "")[:80],
        "website": str(user.get("website") or "")[:160],
        "is_verified": bool(user.get("isVerified")),
        "is_performer": bool(user.get("isPerformer")),
        "is_real_performer": bool(user.get("isRealPerformer")),
        "can_earn": bool(user.get("canEarn")),
        "subscribe_price_usd": round(_num_price(user.get("subscribePrice")), 2),
        "posts_count": _int_val(user.get("postsCount")),
        "photos_count": _int_val(user.get("photosCount")),
        "videos_count": _int_val(user.get("videosCount")),
        "audios_count": _int_val(user.get("audiosCount")),
        "medias_count": _int_val(user.get("mediasCount")),
        # Only expose favorites_count when the user actually has posts — on 0-post
        # fan accounts OF reports huge totals that mislead Jev into seeing creator traction.
        "favorites_count": _int_val(user.get("favoritesCount")) if _int_val(user.get("postsCount")) > 0 else 0,
        "subscribers_count": _int_val(user.get("subscribersCount")),
        "has_stories": bool(user.get("hasStories")),
        "has_pinned_posts": bool(user.get("hasPinnedPosts")),
        "paid_feed": bool(user.get("paidFeed")),
        "tips_enabled": bool(user.get("tipsEnabled")),
        "has_promotions": bool(user.get("promotions")),
        "has_bundles": bool(user.get("subscriptionBundles")),
        "source": str(source or "onlyfans"),
        "we_follow_them": bool(user.get("subscribedBy")),
        "they_follow_us": bool(user.get("subscribedOn")),
    }


def _shrink_jpeg(raw: bytes, edge: int = IMG_EDGE, quality: int = IMG_QUALITY) -> bytes | None:
    """Resize/pad profile image to satisfy Jev's dimension contract:
    min(w, h) >= 280 and max(w, h) <= 1568."""
    if not raw or len(raw) > IMG_MAX_BYTES:
        return None
    try:
        from PIL import Image as PImage
        with PImage.open(io.BytesIO(raw)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if w < 16 or h < 16:
                return None
            # Match vault_jev.shrink: scale so short edge >= 280 and long edge <= 1568.
            k = max(edge / max(w, h), IMG_MIN_EDGE / min(w, h))
            k = min(k, IMG_MAX_EDGE / max(w, h), 1.0 if min(w, h) >= IMG_MIN_EDGE else 9.0)
            nw, nh = max(1, round(w * k)), max(1, round(h * k))
            if (nw, nh) != (w, h):
                im = im.resize((nw, nh), PImage.LANCZOS)
            # Ultra-wide/tall banners can still have one side < 280 after capping the
            # long side at 1568; pad onto a dark canvas so Jev never 400s on dimensions.
            if nw < IMG_MIN_EDGE or nh < IMG_MIN_EDGE:
                pw, ph = max(nw, IMG_MIN_EDGE), max(nh, IMG_MIN_EDGE)
                canvas = PImage.new("RGB", (pw, ph), (20, 20, 20))
                canvas.paste(im, ((pw - nw) // 2, (ph - nh) // 2))
                im = canvas
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=quality)
            return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


async def _download_image_bytes(client: Any, url: str) -> bytes | None:
    if not url or not url.startswith(("http://", "https://")):
        return None
    raw: bytes | None = None
    http_sess = getattr(client, "http", None)
    if http_sess is not None:
        try:
            resp = await asyncio.to_thread(
                lambda: http_sess.get(url, timeout=min(IMG_TIMEOUT_S, getattr(client, "timeout_s", IMG_TIMEOUT_S)))
            )
            if getattr(resp, "status_code", 0) == 200 and getattr(resp, "content", None):
                raw = bytes(resp.content)
        except Exception:  # noqa: BLE001
            log.debug("creator_mute image fetch via client failed url=%s", url[:80])
    if raw is None:
        try:
            async with httpx.AsyncClient(timeout=IMG_TIMEOUT_S, follow_redirects=True) as hc:
                r = await hc.get(url)
                if r.status_code == 200 and r.content:
                    raw = bytes(r.content)
        except Exception:  # noqa: BLE001
            log.debug("creator_mute direct image fetch failed url=%s", url[:80])
            return None
    if not raw:
        return None
    return await asyncio.to_thread(_shrink_jpeg, raw)


async def fetch_profile_images(client: Any, user: dict[str, Any]) -> dict[str, bytes]:
    """Download + shrink the user's profile avatar and header banner for Jev."""
    targets: list[tuple[str, str]] = []
    av = _avatar_url(user)
    hd = _header_url(user)
    if av:
        targets.append(("profile_avatar", av))
    if hd and hd != av:
        targets.append(("profile_header", hd))
    if not targets:
        return {}
    results = await asyncio.gather(
        *(_download_image_bytes(client, url) for _, url in targets),
        return_exceptions=True,
    )
    out: dict[str, bytes] = {}
    for (k, _), res in zip(targets, results):
        if isinstance(res, bytes) and res:
            out[k] = res
    return out


def _build_jev_payload(
    profile: dict[str, Any],
    messages: list[dict[str, Any]],
    images: dict[str, bytes],
) -> tuple[dict[str, Any], list[tuple[str, tuple[str | None, bytes, str]]] | None, dict[str, dict[str, Any]]]:
    questions: dict[str, dict[str, Any]] = {
        "is_of_model_or_creator": _BASE_QUESTIONS["is_of_model_or_creator"],
    }
    if messages:
        questions["is_promo_or_creator_pitch"] = _BASE_QUESTIONS["is_promo_or_creator_pitch"]
    if images:
        questions["looks_like_model_page_image"] = _BASE_QUESTIONS["looks_like_model_page_image"]

    state: dict[str, Any] = {
        "profile": profile,
        "messages": messages,
    }
    if not images:
        body: dict[str, Any] = {
            "model": MODEL,
            "state": state,
            "questions": questions,
        }
        return body, None, questions

    assets: dict[str, dict[str, str]] = {}
    image_parts: list[tuple[str, tuple[str | None, bytes, str]]] = []
    for i, (key_name, img_bytes) in enumerate(images.items()):
        ref = f"<image:{i:032x}>"
        part = f"asset-{i}"
        state[key_name] = ref
        assets[ref] = {"type": "image", "part": part}
        image_parts.append((part, (part, img_bytes, "image/jpeg")))
    body = {
        "model": MODEL,
        "state": state,
        "questions": questions,
        "assets": assets,
    }
    req_bytes = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    files: list[tuple[str, tuple[str | None, bytes, str]]] = [
        ("request", (None, req_bytes, "application/json")),
        *image_parts,
    ]
    return body, files, questions


def _parse_jev_scores(data: dict[str, Any], questions: dict[str, dict[str, Any]]) -> dict[str, float]:
    answers = data.get("answers")
    if not isinstance(answers, dict):
        raise ValueError("missing answers object")
    scores: dict[str, float] = {}
    for qid in questions:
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


def _cost_mc(tokens_in: int) -> int:
    return math.ceil(tokens_in * MILLICENTS_PER_INPUT_TOKEN - 1e-9) if tokens_in > 0 else 0


async def _post_jev_system_one(
    account_id: str,
    fan_id: int,
    profile: dict[str, Any],
    messages: list[dict[str, Any]],
    images: dict[str, bytes],
) -> tuple[dict[str, float], int]:
    prov = llm_providers.PROVIDERS.get(PROVIDER)
    if prov is None:
        raise llm_client.LLMConfigError("typesafe provider missing")
    api_key = await llm_client._tenant_api_key(str(account_id), prov, purpose=PURPOSE)
    url = f"{prov.base_url.rstrip('/')}{SYSTEM_ONE_PATH}"
    body, files, questions = _build_jev_payload(profile, messages, images)

    hold = await llm_client.reserve_external(
        str(account_id),
        PROVIDER,
        MODEL,
        _cost_mc(RESERVE_TOKENS),
        purpose=PURPOSE,
        request={
            "fan_id": int(fan_id),
            "questions": list(questions),
            "images": list(images),
            "messages": len(messages),
        },
        endpoint=SYSTEM_ONE_PATH,
    )
    t0 = time.monotonic()
    tok = 0
    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            **(JEV_HEADERS if files else {}),
        }
        resp = None
        async with httpx.AsyncClient(timeout=JEV_TIMEOUT_S) as hc:
            for attempt in range(JEV_MAX_RETRIES + 1):
                try:
                    if files:
                        resp = await hc.post(url, headers=headers, files=files)
                    else:
                        resp = await hc.post(
                            url,
                            headers={**headers, "Content-Type": "application/json"},
                            json=body,
                        )
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < JEV_MAX_RETRIES:
                        await asyncio.sleep(0.8 * (attempt + 1))
                        continue
                    break
                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt < JEV_MAX_RETRIES:
                        await asyncio.sleep(0.8 * (attempt + 1))
                        continue
                    raise
        if resp is None:
            raise RuntimeError("no response from TypeSafe")
        if resp.status_code >= 400:
            raise llm_client.LLMHTTPError(
                f"typesafe HTTP {resp.status_code}: {(resp.text or '')[:300]}",
                status=resp.status_code,
            )
        parsed = resp.json()
        if not isinstance(parsed, dict):
            raise ValueError("Jev returned non-object JSON")
        scores = _parse_jev_scores(parsed, questions)
        tok = int(((parsed.get("usage") or {}).get("input_tokens")) or 0)
        ms = int(round((time.monotonic() - t0) * 1000))
        await hold.done(
            _cost_mc(tok),
            tokens_in=tok,
            ok=True,
            latency_ms=ms,
            response=json.dumps({k: round(v, 3) for k, v in scores.items()}),
        )
        return scores, ms
    except Exception as e:
        ms = int(round((time.monotonic() - t0) * 1000))
        await hold.done(
            _cost_mc(tok),
            tokens_in=tok,
            ok=False,
            error=f"{type(e).__name__}: {e}"[:300],
            latency_ms=ms,
        )
        raise


async def classify_with_jev(
    account_id: str,
    fan_id: int,
    profile: dict[str, Any],
    messages: list[dict[str, Any]],
    images: dict[str, bytes],
) -> tuple[dict[str, float] | None, int, str | None, list[str]]:
    """Run Jev on (profile, messages, images). If TypeSafe rejects an extreme image
    with HTTP 400, retry once text-only so the model is still classified."""
    used_imgs = list(images.keys())
    try:
        scores, ms = await _post_jev_system_one(account_id, fan_id, profile, messages, images)
        return scores, ms, None, used_imgs
    except llm_client.LLMHTTPError as e:
        if images and e.status == 400:
            try:
                scores, ms = await _post_jev_system_one(account_id, fan_id, profile, messages, {})
                return scores, ms, None, []
            except Exception as e2:  # noqa: BLE001
                return None, 0, f"{type(e2).__name__}: {e2}"[:200], []
        return None, 0, str(e)[:200], used_imgs
    except (llm_client.LLMConfigError, llm_client.LLMCapExceeded) as e:
        return None, 0, str(e)[:200], used_imgs
    except Exception as e:  # noqa: BLE001
        return None, 0, f"{type(e).__name__}: {e}"[:200], used_imgs


def _has_creator_profile_flags(p: dict[str, Any]) -> bool:
    return bool(
        p["is_performer"]
        or p["is_real_performer"]
        or p["can_earn"]
        or p["is_verified"]
        or p["posts_count"] >= 3
        or p["medias_count"] >= 3
        or p["has_stories"]
        or p["paid_feed"]
        or p["has_promotions"]
        or p["has_bundles"]
    )


def _deterministic_rule(
    profile: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    has_images: bool,
) -> tuple[bool | None, str, float, str]:
    """Fast deterministic classification for slam-dunk models and blank fans.
    Returns (is_model_or_None, method, score, reason)."""
    price = profile["subscribe_price_usd"]
    posts = profile["posts_count"]
    media_total = profile["photos_count"] + profile["videos_count"] + profile["audios_count"]

    if price > 0 and posts >= 5:
        return (
            True,
            "rule:paid_creator_page",
            1.0,
            f"paid creator page (${price:.2f}/mo, {posts} posts)",
        )

    for m in messages:
        if _num_price(m.get("price_usd")) > 0:
            return (
                True,
                "rule:sent_ppv",
                1.0,
                f"sent paid PPV (${_num_price(m.get('price_usd')):.2f})",
            )

    for m in messages:
        if m.get("has_strong_promo_html"):
            return (
                True,
                "rule:promo_html",
                0.98,
                "sent OF promo-editor / onlyfans.com blast",
            )

    if (
        (profile["is_real_performer"] or profile["can_earn"] or profile["is_performer"])
        and posts >= 30
        and max(media_total, profile["medias_count"]) >= 30
        and (profile["favorites_count"] >= 500 or profile["subscribers_count"] >= 50)
    ):
        return (
            True,
            "rule:active_creator_storefront",
            0.99,
            f"active creator page ({posts} posts, {profile['favorites_count']} likes)",
        )

    is_blank = (
        price == 0
        and posts == 0
        and media_total == 0
        and profile["medias_count"] == 0
        and not profile["is_verified"]
        and not profile["is_performer"]
        and not profile["is_real_performer"]
        and not profile["can_earn"]
        and not profile["has_stories"]
        and not profile["paid_feed"]
        and not profile["has_promotions"]
        and not profile["has_bundles"]
        and not profile["bio"]
        and not profile["website"]
        and not has_images
        and not messages
        and profile["source"] != "creator_we_follow"
    )
    if is_blank:
        return (
            False,
            "rule:blank_fan",
            0.0,
            "blank fan profile (0 posts, no bio/images/messages)",
        )

    return None, "", 0.0, ""


def _decide_from_jev(
    profile: dict[str, Any],
    scores: dict[str, float],
    images_checked: list[str],
    messages_checked: int,
) -> tuple[bool, float, str]:
    p_model = float(scores.get("is_of_model_or_creator", 0.0))
    p_promo = float(scores.get("is_promo_or_creator_pitch", 0.0))
    p_img = float(scores.get("looks_like_model_page_image", 0.0))

    parts = [f"model {round(p_model * 100)}%"]
    if messages_checked:
        parts.append(f"promo {round(p_promo * 100)}%")
    if images_checked:
        parts.append(f"img {round(p_img * 100)}%")
    score_txt = " · ".join(parts)

    posts = int(profile.get("posts_count") or 0)
    has_bio = bool((profile.get("bio") or "").strip())
    if p_promo >= 0.75:
        is_model = True
    elif p_img >= 0.70 and p_model >= 0.70:
        is_model = True
    elif posts >= 3 and p_model >= 0.80:
        is_model = True
    elif p_model >= 0.92 and (has_bio or posts >= 1 or p_img >= 0.45):
        is_model = True
    else:
        is_model = False
    top_score = max(p_model, p_promo, p_img if p_model >= 0.70 else 0.0)
    if is_model:
        why = f"Jev {score_txt} — model/creator detected"
    else:
        why = f"Jev {score_txt} — regular fan"
    return is_model, round(top_score, 3), why


def _fallback_heuristic(
    profile: dict[str, Any],
    messages: list[dict[str, Any]],
) -> tuple[bool, float, str]:
    for m in messages:
        txt = m.get("text") or ""
        if m.get("has_promo_formatting") or _FALLBACK_MSG_PROMO_RE.search(txt):
            return True, 0.85, "fallback heuristic: creator promo message"
    bio = f"{profile.get('name', '')} {profile.get('bio', '')} {profile.get('website', '')}"
    if _FALLBACK_BIO_MODEL_RE.search(bio) and (
        _has_creator_profile_flags(profile) or profile["source"] == "creator_we_follow"
    ):
        return True, 0.80, "fallback heuristic: creator bio + profile flags"
    if (
        (profile["is_real_performer"] or profile["can_earn"])
        and profile["posts_count"] >= 5
        and (profile["photos_count"] + profile["videos_count"]) >= 5
    ):
        return True, 0.80, f"fallback heuristic: earning performer ({profile['posts_count']} posts)"
    return False, 0.15, "fallback heuristic: no strong creator signals"


def _format_db_messages(rows: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in reversed(rows[-MAX_MESSAGES_FOR_JEV:]):
        raw_body = str(getattr(r, "body", "") or "")
        text = _strip_html(raw_body)[:280]
        price_cents = int(getattr(r, "price_cents", 0) or 0)
        media_count = int(getattr(r, "media_count", 0) or 0)
        if not text and price_cents <= 0 and media_count <= 0:
            continue
        out.append({
            "text": text,
            "price_usd": round(price_cents / 100.0, 2),
            "media_count": media_count,
            "has_promo_formatting": bool(_PROMO_HTML_RE.search(raw_body)),
            "has_strong_promo_html": bool(_PROMO_STRONG_HTML_RE.search(raw_body)),
        })
    return out


def _format_live_messages(msgs: list[dict[str, Any]], fan_id: int) -> list[dict[str, Any]]:
    """Keep ONLY messages positively sent by `fan_id`. OF's `skip_users=all`
    often omits `fromUser.id` on outbound messages — never treat an unattributed
    message as inbound from the fan."""
    out: list[dict[str, Any]] = []
    for m in reversed(msgs):
        fu = m.get("fromUser") or {}
        if fu.get("id") is None or str(fu.get("id")) != str(fan_id):
            continue
        raw_body = str(m.get("text") or m.get("rawText") or "")
        text = _strip_html(raw_body)[:280]
        price = _num_price(m.get("price"))
        mc = _int_val(m.get("mediaCount") or len(m.get("media") or []))
        if not text and price <= 0 and mc <= 0:
            continue
        out.append({
            "text": text,
            "price_usd": round(price, 2),
            "media_count": mc,
            "has_promo_formatting": bool(_PROMO_HTML_RE.search(raw_body)),
            "has_strong_promo_html": bool(_PROMO_STRONG_HTML_RE.search(raw_body)),
        })
        if len(out) >= MAX_MESSAGES_FOR_JEV:
            break
    return out


def _jev_message_view(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "text": m["text"],
            "price_usd": m["price_usd"],
            "media_count": m["media_count"],
            "has_promo_formatting": m["has_promo_formatting"],
        }
        for m in messages[-MAX_MESSAGES_FOR_JEV:]
    ]


async def _persist_verdict(
    account_id: str,
    fan_id: int,
    *,
    user: dict[str, Any],
    status: str,
    is_muted: bool | None,
    meta: dict[str, Any],
    write_skip: bool,
) -> None:
    now = datetime.utcnow()
    meta_blob = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))[:2000]
    update_set: dict[str, Any] = {
        "creator_check_status": status,
        "creator_check_at": now,
        "creator_check_json": meta_blob,
        "updated_at": now,
    }
    if user.get("username"):
        update_set["of_username"] = str(user["username"])
    if user.get("name"):
        update_set["of_display_name"] = str(user["name"])
    av = _avatar_url(user)
    if av:
        update_set["avatar_url"] = av
    if is_muted is not None:
        update_set["is_muted"] = bool(is_muted)

    src = (
        "fan" if user.get("subscribedOn")
        else "creator_we_follow" if user.get("subscribedBy")
        else "onlyfans"
    )
    async with get_session() as s:
        await s.execute(
            sqlite_insert(Fan)
            .values(
                account_id=str(account_id),
                fan_id=int(fan_id),
                of_username=user.get("username"),
                of_display_name=user.get("name"),
                avatar_url=av,
                source=src,
                is_muted=bool(is_muted) if is_muted is not None else False,
                creator_check_status=status,
                creator_check_at=now,
                creator_check_json=meta_blob,
            )
            .on_conflict_do_update(
                index_elements=["account_id", "fan_id"],
                set_=update_set,
            )
        )
    if write_skip:
        await mark_muted_creator_skip(account_id, fan_id, now=now)


async def evaluate_and_automute_one(
    account_id: str,
    fan_id: int,
    client: Any,
    *,
    seed_user: dict[str, Any] | None = None,
    db_fan: Any = None,
    db_messages: list[dict[str, Any]] | None = None,
    chat_muted: bool | None = None,
    chat_last_msg: dict[str, Any] | None = None,
    dry_run: bool = False,
    force_recheck: bool = False,
    jev_sem: asyncio.Semaphore | None = None,
    of_lock: asyncio.Lock | None = None,
) -> dict[str, Any]:
    """Inspect one subscriber/user using profile info, page images, and messages,
    call Jev when needed, and auto-mute on OF + DB if classified as a model."""
    t0 = time.monotonic()
    aid = str(account_id)
    fid = int(fan_id)

    if db_fan is None:
        async with get_session() as s:
            db_fan = await s.get(Fan, (aid, fid))

    user: dict[str, Any] = dict(seed_user or {})
    local_spend_cents = int(getattr(db_fan, "lifetime_spend_cents", 0) or 0)
    of_spend_cents = _of_spent_cents(user)
    spend_cents = max(local_spend_cents, of_spend_cents)
    source = str(getattr(db_fan, "source", "") or (
        "fan" if user.get("subscribedOn")
        else "creator_we_follow" if user.get("subscribedBy")
        else "onlyfans"
    ))
    existing_status = getattr(db_fan, "creator_check_status", None)
    existing_at = getattr(db_fan, "creator_check_at", None)
    already_muted = bool(chat_muted) if chat_muted is not None else bool(getattr(db_fan, "is_muted", False))

    def _base_item(**kw: Any) -> dict[str, Any]:
        return {
            "fan_id": fid,
            "username": user.get("username") or getattr(db_fan, "of_username", None),
            "name": user.get("name") or getattr(db_fan, "of_display_name", None),
            "avatar": _avatar_url(user) or getattr(db_fan, "avatar_url", None),
            "ms": int(round((time.monotonic() - t0) * 1000)),
            "at": datetime.utcnow().isoformat() + "Z",
            **kw,
        }

    if spend_cents > 0:
        return _base_item(
            verdict="payer",
            is_model=False,
            muted_now=False,
            method="guard:payer",
            score=0.0,
            jev_scores=None,
            reason=f"paying fan (${spend_cents / 100:.2f}) — protected",
            signals={"spend_usd": round(spend_cents / 100.0, 2), "source": source},
            jev_error=None,
        )

    if existing_status == "unmuted_override" and not force_recheck:
        return _base_item(
            verdict="override",
            is_model=False,
            muted_now=False,
            method="guard:unmuted_override",
            score=None,
            jev_scores=None,
            reason="manually unmuted by operator — skipped",
            signals={"spend_usd": 0.0, "source": source},
            jev_error=None,
        )

    if already_muted and not force_recheck:
        known_model = (existing_status == "model" or source == "creator_we_follow")
        if not known_model and existing_status is None:
            quick_profile = build_profile_summary(user, source=source)
            quick_msgs = list(db_messages or [])
            if chat_last_msg and isinstance(chat_last_msg, dict):
                quick_msgs = (quick_msgs + _format_live_messages([chat_last_msg], fid))[-MAX_MESSAGES_FOR_JEV:]
            det_m, det_method, det_score, det_reason = _deterministic_rule(
                quick_profile, quick_msgs, has_images=bool(_avatar_url(user) or _header_url(user)),
            )
            if det_m is True:
                known_model = True
                if not dry_run:
                    await _persist_verdict(
                        aid, fid, user=user, status="model", is_muted=True,
                        meta={"verdict": "already_muted", "method": det_method, "score": det_score, "reason": det_reason},
                        write_skip=True,
                    )
        elif not dry_run and known_model:
            await mark_muted_creator_skip(aid, fid)
        return _base_item(
            verdict="already_muted",
            is_model=known_model,
            muted_now=False,
            method="already_muted",
            score=None,
            jev_scores=None,
            reason="chat already muted on OnlyFans",
            signals={"spend_usd": 0.0, "source": source},
            jev_error=None,
        )

    # Cached fresh fan verdict when no new inbound message arrived since last check.
    last_in_at = getattr(db_fan, "last_message_received_at", None)
    if (
        not force_recheck
        and existing_status == "fan"
        and existing_at is not None
        and (datetime.utcnow() - existing_at) < timedelta(days=RECHECK_TTL_DAYS)
        and (last_in_at is None or last_in_at <= existing_at)
        and not chat_last_msg
    ):
        cached_meta: dict[str, Any] = {}
        try:
            cached_meta = json.loads(getattr(db_fan, "creator_check_json", None) or "{}") or {}
        except Exception:
            cached_meta = {}
        return _base_item(
            verdict="fan",
            is_model=False,
            muted_now=False,
            method="cached:fan",
            score=cached_meta.get("score"),
            jev_scores=cached_meta.get("jev_scores"),
            reason=cached_meta.get("reason") or "previously checked — regular fan",
            signals=cached_meta.get("signals") or {"spend_usd": 0.0, "source": source},
            jev_error=None,
        )

    # Fetch full OF profile when seed_user is missing profile-page fields.
    if not _has_full_profile(user):
        try:
            if of_lock is not None:
                async with of_lock:
                    fetched = await asyncio.to_thread(client.get_user, fid)
                    await asyncio.sleep(OF_PACE_S)
            else:
                fetched = await asyncio.to_thread(client.get_user, fid)
            if isinstance(fetched, dict):
                user.update(fetched)
        except Exception as e:  # noqa: BLE001
            log.warning("creator_mute get_user failed account=%s fan=%s: %s", aid, fid, e)
            err_s = str(e)
            is_404 = (
                getattr(getattr(e, "response", None), "status_code", None) == 404
                or "404 " in err_s
                or "User not found" in err_s
            )
            if is_404 or not user:
                return _base_item(
                    verdict="error",
                    is_model=False,
                    muted_now=False,
                    method="error:not_found" if is_404 else "error:get_user",
                    score=None,
                    jev_scores=None,
                    reason=("user deleted / not found (404)" if is_404 else f"profile lookup failed: {err_s[:120]}"),
                    signals={"spend_usd": 0.0, "source": source},
                    jev_error=None,
                )

    # Re-check OF spend after full profile fetch so paying fans are always protected.
    spend_cents = max(local_spend_cents, _of_spent_cents(user))
    if spend_cents > 0:
        if not dry_run:
            await _persist_verdict(
                aid, fid, user=user, status="payer", is_muted=None,
                meta={"verdict": "payer", "spend_cents": spend_cents}, write_skip=False,
            )
        return _base_item(
            verdict="payer",
            is_model=False,
            muted_now=False,
            method="guard:payer",
            score=0.0,
            jev_scores=None,
            reason=f"paying fan (${spend_cents / 100:.2f}) — protected",
            signals={"spend_usd": round(spend_cents / 100.0, 2), "source": source},
            jev_error=None,
        )

    # Gather inbound messages (local DB + chat preview + optional live fallback).
    messages: list[dict[str, Any]] = list(db_messages or [])
    if not messages and db_messages is None:
        async with get_session() as s:
            rows = (await s.execute(
                select(Message)
                .where(
                    Message.account_id == aid,
                    Message.fan_id == fid,
                    Message.direction == "in",
                )
                .order_by(Message.created_at.desc())
                .limit(MAX_MESSAGES_FOR_JEV)
            )).scalars().all()
        messages = _format_db_messages(list(rows))

    if chat_last_msg and isinstance(chat_last_msg, dict):
        live_one = _format_live_messages([chat_last_msg], fid)
        if live_one and (not messages or messages[-1]["text"] != live_one[-1]["text"]):
            messages = (messages + live_one)[-MAX_MESSAGES_FOR_JEV:]

    profile = build_profile_summary(user, source=source)
    has_img_urls = bool(_avatar_url(user) or _header_url(user))

    # Fast deterministic pass first.
    det_model, method, score, reason = _deterministic_rule(profile, messages, has_images=has_img_urls)
    jev_scores: dict[str, float] | None = None
    jev_error: str | None = None
    images_checked: list[str] = []

    if det_model is None:
        # If we have no messages locally AND user might have unscraped DMs (e.g.
        # creator_we_follow or creator flags), grab one recent page from OF.
        if not messages and hasattr(client, "get_messages") and (
            source == "creator_we_follow"
            or _has_creator_profile_flags(profile)
            or bool(user.get("lastSeen"))
        ):
            try:
                if of_lock is not None:
                    async with of_lock:
                        mp = await asyncio.to_thread(client.get_messages, fid, limit=10)
                        await asyncio.sleep(OF_PACE_S)
                else:
                    mp = await asyncio.to_thread(client.get_messages, fid, limit=10)
                live_list = mp.get("list") if isinstance(mp, dict) else (mp if isinstance(mp, list) else [])
                if live_list:
                    messages = _format_live_messages(live_list, fid)
                    # Re-check fast deterministic rules in case live DMs contain PPV/promo HTML.
                    det_model, method, score, reason = _deterministic_rule(
                        profile, messages, has_images=has_img_urls,
                    )
            except Exception:  # noqa: BLE001
                log.debug("creator_mute get_messages failed account=%s fan=%s", aid, fid)

    if det_model is None:
        images = await fetch_profile_images(client, user)
        if jev_sem is not None:
            async with jev_sem:
                jev_scores, _, jev_error, images_checked = await classify_with_jev(
                    aid, fid, profile, _jev_message_view(messages), images,
                )
        else:
            jev_scores, _, jev_error, images_checked = await classify_with_jev(
                aid, fid, profile, _jev_message_view(messages), images,
            )

        if jev_scores is not None:
            is_model, score, reason = _decide_from_jev(
                profile, jev_scores, images_checked, len(messages),
            )
            method = "jev"
        else:
            is_model, score, reason = _fallback_heuristic(profile, messages)
            method = "heuristic"
    else:
        is_model = det_model

    signals = {
        "subscribe_price": profile["subscribe_price_usd"],
        "posts_count": profile["posts_count"],
        "photos_count": profile["photos_count"],
        "videos_count": profile["videos_count"],
        "is_verified": profile["is_verified"],
        "is_performer": profile["is_performer"] or profile["is_real_performer"],
        "can_earn": profile["can_earn"],
        "messages_checked": len(messages),
        "images_checked": [k.removeprefix("profile_") for k in images_checked],
        "spend_usd": 0.0,
        "source": source,
    }

    muted_now = False
    verdict = "fan"
    if is_model:
        if dry_run:
            verdict = "already_muted" if already_muted else "would_mute"
        else:
            if not already_muted:
                try:
                    if of_lock is not None:
                        async with of_lock:
                            await asyncio.to_thread(client.mute_chat, fid)
                            await asyncio.sleep(OF_PACE_S)
                    else:
                        await asyncio.to_thread(client.mute_chat, fid)
                    muted_now = True
                except Exception as e:  # noqa: BLE001
                    log.warning("creator_mute mute_chat failed account=%s fan=%s: %s", aid, fid, e)
                    return _base_item(
                        verdict="error",
                        is_model=True,
                        muted_now=False,
                        method=method,
                        score=score,
                        jev_scores=jev_scores,
                        reason=f"detected model ({reason}) but OF mute failed: {str(e)[:100]}",
                        signals=signals,
                        jev_error=jev_error,
                    )
            verdict = "muted" if muted_now else "already_muted"
            await _persist_verdict(
                aid, fid, user=user, status="model", is_muted=True,
                meta={
                    "verdict": verdict, "method": method, "score": score,
                    "jev_scores": jev_scores, "reason": reason, "signals": signals,
                },
                write_skip=True,
            )
    else:
        verdict = "fan"
        if not dry_run:
            await _persist_verdict(
                aid, fid, user=user, status="fan", is_muted=None,
                meta={
                    "verdict": "fan", "method": method, "score": score,
                    "jev_scores": jev_scores, "reason": reason, "signals": signals,
                },
                write_skip=False,
            )

    return _base_item(
        verdict=verdict,
        is_model=is_model,
        muted_now=muted_now,
        method=method,
        score=score,
        jev_scores=jev_scores,
        reason=reason,
        signals=signals,
        jev_error=jev_error,
    )


def _page_items(resp: Any) -> tuple[list[dict[str, Any]], bool | None]:
    if isinstance(resp, list):
        return [r for r in resp if isinstance(r, dict)], None
    if isinstance(resp, dict):
        rows = resp.get("list")
        if not isinstance(rows, list):
            rows = resp.get("users")
        if isinstance(rows, list):
            hm = resp.get("hasMore")
            return [r for r in rows if isinstance(r, dict)], (bool(hm) if hm is not None else None)
    return [], False


def _collect_candidates_blocking(
    client: Any,
    limit: int,
    *,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, bool], dict[int, dict[str, Any]]]:
    """Fetch up to `limit` (default 1000) most-recent subscribers from OF
    (`/subscriptions/subscribers/latest`, falling back to `/subscriptions/subscribers`),
    plus recent chat metadata (`isMutedNotifications` + `lastMessage`) and any
    un-subbed inbox chats (such as `creator_we_follow` promo spammers) within the cap."""
    cap = max(1, min(int(limit or DEFAULT_SUBS_CAP), MAX_SUBS_CAP))
    candidates: list[dict[str, Any]] = []
    seen: set[int] = set()
    muted_by_id: dict[int, bool] = {}
    last_msg_by_id: dict[int, dict[str, Any]] = {}

    # 1. Most recent subscribers (prefer `/subscriptions/subscribers/latest`, which
    #    actually orders newest-first; `/subscriptions/subscribers` sorts ascending by id).
    use_latest = hasattr(client, "latest_subscribers")
    offset = 0
    max_pages = max(1, (cap + SUBS_PAGE_SIZE - 1) // SUBS_PAGE_SIZE + 5)
    for _ in range(max_pages):
        if len(candidates) >= cap or (cancel_check and cancel_check()):
            break
        try:
            if use_latest:
                page = client.latest_subscribers(limit=SUBS_PAGE_SIZE, offset=offset)
            else:
                page = client.subscribers(
                    type="active",
                    limit=SUBS_PAGE_SIZE,
                    offset=offset,
                    sort="-users.last_activity",
                )
        except Exception as e:  # noqa: BLE001
            if use_latest and offset == 0:
                log.debug("creator_mute latest_subscribers failed, falling back to subscribers: %s", e)
                use_latest = False
                continue
            log.warning("creator_mute subscribers page offset=%d failed: %s", offset, e)
            break
        rows, has_more = _page_items(page)
        if not rows:
            if use_latest and offset == 0:
                use_latest = False
                continue
            break
        added = 0
        for u in rows:
            uid = u.get("id")
            if uid is None:
                continue
            try:
                fid = int(uid)
            except (TypeError, ValueError):
                continue
            if fid in seen:
                continue
            seen.add(fid)
            candidates.append(u)
            added += 1
            if len(candidates) >= cap:
                break
        if added == 0 or has_more is False:
            break
        offset += len(rows)
        time.sleep(OF_PACE_S)

    # 2. Recent chats for live `isMutedNotifications` + `lastMessage` and any
    #    peer-creators we follow who aren't in our subscribers list.
    chat_cap = min(CHAT_META_CAP, max(cap, 40))
    chat_seen: set[int] = set()
    chat_offset = 0
    chat_pages = max(1, (chat_cap + SUBS_PAGE_SIZE - 1) // SUBS_PAGE_SIZE + 2)
    for _ in range(chat_pages):
        if len(chat_seen) >= chat_cap or (cancel_check and cancel_check()):
            break
        try:
            page = client.list_chats(
                limit=SUBS_PAGE_SIZE,
                offset=chat_offset,
                order="recent",
                skip_users=None,
            )
        except Exception as e:  # noqa: BLE001
            log.debug("creator_mute list_chats offset=%d failed: %s", chat_offset, e)
            break
        rows, has_more = _page_items(page)
        if not rows:
            break
        added_chat = 0
        for ch in rows:
            wu = ch.get("withUser") if isinstance(ch.get("withUser"), dict) else {}
            cid = wu.get("id") or ch.get("id")
            if cid is None:
                continue
            try:
                fid = int(cid)
            except (TypeError, ValueError):
                continue
            if fid in chat_seen:
                continue
            chat_seen.add(fid)
            added_chat += 1
            if "isMutedNotifications" in ch:
                muted_by_id[fid] = bool(ch.get("isMutedNotifications"))
            lm = ch.get("lastMessage")
            if isinstance(lm, dict):
                last_msg_by_id[fid] = lm
            if fid not in seen:
                if len(candidates) < cap:
                    seen.add(fid)
                    candidates.append(wu if wu.get("id") else {"id": fid})
                elif wu.get("subscribedBy") and not wu.get("subscribedOn") and not muted_by_id.get(fid):
                    # Unmuted peer-creator we follow in our recent inbox: keep total <= cap
                    # by placing them ahead of the oldest subscriber tail slot.
                    seen.add(fid)
                    candidates.insert(0, wu)
                    candidates = candidates[:cap]
        if added_chat == 0 or has_more is False:
            break
        chat_offset += len(rows)
        time.sleep(OF_PACE_S)

    return candidates[:cap], muted_by_id, last_msg_by_id


async def _preload_db_context(
    account_id: str, fan_ids: list[int],
) -> tuple[dict[int, Fan], dict[int, list[dict[str, Any]]]]:
    aid = str(account_id)
    fans_map: dict[int, Fan] = {}
    msgs_map: dict[int, list[dict[str, Any]]] = {fid: [] for fid in fan_ids}
    if not fan_ids:
        return fans_map, msgs_map

    async with get_session() as s:
        for i in range(0, len(fan_ids), 200):
            chunk = fan_ids[i:i + 200]
            frows = (await s.execute(
                select(Fan).where(Fan.account_id == aid, Fan.fan_id.in_(chunk))
            )).scalars().all()
            for f in frows:
                fans_map[int(f.fan_id)] = f

            mrows = (await s.execute(
                select(Message)
                .where(
                    Message.account_id == aid,
                    Message.fan_id.in_(chunk),
                    Message.direction == "in",
                )
                .order_by(Message.fan_id, Message.created_at.desc())
            )).scalars().all()
            grouped: dict[int, list[Any]] = {}
            for m in mrows:
                bucket = grouped.setdefault(int(m.fan_id), [])
                if len(bucket) < MAX_MESSAGES_FOR_JEV:
                    bucket.append(m)
            for fid, rows in grouped.items():
                msgs_map[fid] = _format_db_messages(rows)

    return fans_map, msgs_map


@dataclass
class AutoMuteJob:
    job_id: str
    account_id: str
    limit: int
    dry_run: bool
    force_recheck: bool
    status: str = "running"          # running | done | cancelled | error
    phase: str = "fetching_subs"     # fetching_subs | scanning | done
    total_candidates: int = 0
    checked: int = 0
    muted: int = 0
    would_mute: int = 0
    already_muted: int = 0
    kept: int = 0
    skipped_payer: int = 0
    skipped_override: int = 0
    errors: int = 0
    jev_calls: int = 0
    error: str | None = None
    started_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    finished_at: str | None = None
    _seq: int = 0
    _items: list[dict[str, Any]] = field(default_factory=list)
    _cancel: bool = False
    _task: asyncio.Task | None = None

    def push_item(self, item: dict[str, Any]) -> None:
        self._seq += 1
        entry = {"seq": self._seq, **item}
        self._items.append(entry)
        if len(self._items) > JOB_MAX_ITEMS:
            self._items = self._items[-JOB_MAX_ITEMS:]
        self.checked += 1
        v = item.get("verdict")
        if v == "muted":
            self.muted += 1
        elif v == "would_mute":
            self.would_mute += 1
        elif v == "already_muted":
            self.already_muted += 1
        elif v == "fan":
            self.kept += 1
        elif v == "payer":
            self.skipped_payer += 1
        elif v == "override":
            self.skipped_override += 1
        elif v == "error":
            self.errors += 1
        if item.get("method") == "jev":
            self.jev_calls += 1

    def snapshot(self, since: int = 0) -> dict[str, Any]:
        items = [it for it in self._items if int(it.get("seq", 0)) > since]
        return {
            "job_id": self.job_id,
            "account_id": self.account_id,
            "limit": self.limit,
            "dry_run": self.dry_run,
            "force_recheck": self.force_recheck,
            "status": self.status,
            "phase": self.phase,
            "total_candidates": self.total_candidates,
            "checked": self.checked,
            "muted": self.muted,
            "would_mute": self.would_mute,
            "already_muted": self.already_muted,
            "kept": self.kept,
            "skipped_payer": self.skipped_payer,
            "skipped_override": self.skipped_override,
            "errors": self.errors,
            "jev_calls": self.jev_calls,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "last_seq": self._seq,
            "items": items,
        }


_jobs: dict[str, AutoMuteJob] = {}
_latest_by_account: dict[str, str] = {}


def _prune_jobs() -> None:
    if len(_jobs) <= JOB_RETAIN_COUNT:
        return
    done_ids = [
        jid for jid, j in _jobs.items()
        if j.status != "running" and _latest_by_account.get(j.account_id) != jid
    ]
    for jid in done_ids[:max(0, len(_jobs) - JOB_RETAIN_COUNT)]:
        _jobs.pop(jid, None)


def get_job(job_id: str, *, account_id: str | None = None) -> AutoMuteJob | None:
    j = _jobs.get(job_id)
    if j is None:
        return None
    if account_id is not None and str(j.account_id) != str(account_id):
        return None
    return j


def get_latest_job_for_account(account_id: str) -> AutoMuteJob | None:
    jid = _latest_by_account.get(str(account_id))
    return _jobs.get(jid) if jid else None


def cancel_job(job_id: str, *, account_id: str | None = None) -> AutoMuteJob | None:
    j = get_job(job_id, account_id=account_id)
    if j is None:
        return None
    j._cancel = True
    if j.status == "running":
        j.status = "cancelled"
        j.phase = "done"
        j.finished_at = datetime.utcnow().isoformat() + "Z"
    return j


async def run_scan(
    account_id: str,
    client: Any,
    *,
    limit: int | None = None,
    dry_run: bool = False,
    force_recheck: bool = False,
    job: AutoMuteJob | None = None,
) -> dict[str, Any]:
    """Scan up to `limit` (default 1000) recent subscribers + recent chats,
    evaluate each with profile info + page images + messages + Jev, and mute
    every detected model/creator."""
    aid = str(account_id)
    cap = DEFAULT_SUBS_CAP if (limit is None or int(limit) <= 0) else min(int(limit), MAX_SUBS_CAP)
    if job is None:
        job = AutoMuteJob(
            job_id=f"am_{uuid.uuid4().hex[:10]}",
            account_id=aid,
            limit=cap,
            dry_run=dry_run,
            force_recheck=force_recheck,
        )

    try:
        job.phase = "fetching_subs"
        candidates, muted_by_id, last_msg_by_id = await asyncio.to_thread(
            _collect_candidates_blocking,
            client,
            cap,
            cancel_check=lambda: job._cancel,
        )
        if job._cancel:
            job.status = "cancelled"
            job.phase = "done"
            job.finished_at = datetime.utcnow().isoformat() + "Z"
            return job.snapshot()

        # Fallback to local DB fans if OF returned 0 candidates.
        if not candidates:
            async with get_session() as s:
                frows = (await s.execute(
                    select(Fan)
                    .where(Fan.account_id == aid)
                    .order_by(Fan.last_message_received_at.desc(), Fan.updated_at.desc())
                    .limit(cap)
                )).scalars().all()
            candidates = [
                {
                    "id": int(f.fan_id),
                    "username": f.of_username,
                    "name": f.of_display_name,
                    "avatar": f.avatar_url,
                }
                for f in frows
            ]

        job.total_candidates = len(candidates)
        job.phase = "scanning"

        fan_ids = [int(u["id"]) for u in candidates if u.get("id") is not None]
        fans_map, msgs_map = await _preload_db_context(aid, fan_ids)

        jev_sem = asyncio.Semaphore(JEV_CONCURRENCY)
        of_lock = asyncio.Lock()

        # Run in bounded windows so items stream into the popup in real time while
        # still keeping Jev calls parallelized up to JEV_CONCURRENCY.
        window = JEV_CONCURRENCY * 2
        for start in range(0, len(candidates), window):
            if job._cancel:
                break
            batch = candidates[start:start + window]

            async def _one(u: dict[str, Any]) -> dict[str, Any]:
                fid = int(u["id"])
                return await evaluate_and_automute_one(
                    aid,
                    fid,
                    client,
                    seed_user=u,
                    db_fan=fans_map.get(fid),
                    db_messages=msgs_map.get(fid),
                    chat_muted=muted_by_id.get(fid),
                    chat_last_msg=last_msg_by_id.get(fid),
                    dry_run=dry_run,
                    force_recheck=force_recheck,
                    jev_sem=jev_sem,
                    of_lock=of_lock,
                )

            tasks = [asyncio.create_task(_one(u)) for u in batch]
            for fut in asyncio.as_completed(tasks):
                try:
                    item = await fut
                except Exception as e:  # noqa: BLE001
                    item = {
                        "fan_id": 0,
                        "username": None,
                        "name": None,
                        "avatar": None,
                        "verdict": "error",
                        "is_model": False,
                        "muted_now": False,
                        "method": "error",
                        "score": None,
                        "jev_scores": None,
                        "reason": f"{type(e).__name__}: {e}"[:150],
                        "signals": {},
                        "jev_error": None,
                        "ms": 0,
                        "at": datetime.utcnow().isoformat() + "Z",
                    }
                job.push_item(item)

        if job.muted > 0 and not dry_run:
            relay_cache.invalidate("list_chats", aid)
            relay_cache.invalidate("roster_count", aid)

        job.status = "cancelled" if job._cancel else "done"
        job.phase = "done"
        job.finished_at = datetime.utcnow().isoformat() + "Z"
        return job.snapshot()
    except Exception as e:  # noqa: BLE001
        log.warning("creator_mute scan failed account=%s: %s", aid, e, exc_info=True)
        job.status = "error"
        job.phase = "done"
        job.error = f"{type(e).__name__}: {e}"[:300]
        job.finished_at = datetime.utcnow().isoformat() + "Z"
        return job.snapshot()


def start_scan_job(
    account_id: str,
    client: Any,
    *,
    limit: int | None = None,
    dry_run: bool = False,
    force_recheck: bool = False,
) -> AutoMuteJob:
    aid = str(account_id)
    existing = get_latest_job_for_account(aid)
    if existing is not None and existing.status == "running":
        return existing

    cap = DEFAULT_SUBS_CAP if (limit is None or int(limit) <= 0) else min(int(limit), MAX_SUBS_CAP)
    job = AutoMuteJob(
        job_id=f"am_{uuid.uuid4().hex[:10]}",
        account_id=aid,
        limit=cap,
        dry_run=bool(dry_run),
        force_recheck=bool(force_recheck),
    )
    _jobs[job.job_id] = job
    _latest_by_account[aid] = job.job_id
    _prune_jobs()
    job._task = asyncio.create_task(
        run_scan(
            aid,
            client,
            limit=cap,
            dry_run=job.dry_run,
            force_recheck=job.force_recheck,
            job=job,
        )
    )
    return job


_inbound_inflight: set[tuple[str, int]] = set()


async def maybe_auto_mute_on_inbound(account_id: str, fan_id: int) -> bool:
    """Real-time guard called on inbound DMs for unchecked $0 senders.
    Returns True if the sender was detected as a model and auto-muted. Never raises."""
    aid = str(account_id)
    fid = int(fan_id)
    key = (aid, fid)
    if key in _inbound_inflight:
        return False

    try:
        async with get_session() as s:
            fan = await s.get(Fan, (aid, fid))
        if fan is None:
            return False
        if int(getattr(fan, "lifetime_spend_cents", 0) or 0) > 0:
            return False
        status = getattr(fan, "creator_check_status", None)
        if status == "unmuted_override":
            return False
        if getattr(fan, "is_muted", False) and status == "model":
            await mark_muted_creator_skip(aid, fid)
            return True
        if status == "fan":
            # Only re-check a previously-cleared fan if their newest message looks promotional.
            async with get_session() as s:
                latest_body = (await s.execute(
                    select(Message.body)
                    .where(
                        Message.account_id == aid,
                        Message.fan_id == fid,
                        Message.direction == "in",
                    )
                    .order_by(Message.created_at.desc())
                    .limit(1)
                )).scalar_one_or_none()
            if not (latest_body and (
                _PROMO_HTML_RE.search(latest_body) or _FALLBACK_MSG_PROMO_RE.search(_strip_html(latest_body))
            )):
                return False

        import automation_executor as ax
        try:
            client = await asyncio.to_thread(ax._make_client, aid)
        except Exception:
            # No live OF session in this process (or unit test without session) → skip silently.
            return False

        _inbound_inflight.add(key)
        try:
            res = await asyncio.wait_for(
                evaluate_and_automute_one(
                    aid,
                    fid,
                    client,
                    db_fan=fan,
                    dry_run=False,
                    force_recheck=(status == "fan"),
                ),
                timeout=15.0,
            )
            if res.get("muted_now"):
                relay_cache.invalidate("list_chats", aid)
                relay_cache.invalidate("roster_count", aid)
                log.info(
                    "inbound_auto_muted_model account=%s fan=%s method=%s reason=%s",
                    aid, fid, res.get("method"), res.get("reason"),
                )
            return bool(res.get("is_model"))
        finally:
            _inbound_inflight.discard(key)
    except Exception:  # noqa: BLE001
        log.debug("maybe_auto_mute_on_inbound failed account=%s fan=%s", aid, fid, exc_info=True)
        return False


async def record_manual_mute_state(account_id: str, fan_id: int, *, muted: bool) -> None:
    """Keep local Fan.is_muted, SkipList('muted_creator'), and operator override
    in sync immediately when an operator toggles mute in the UI."""
    from automations._common import clear_muted_creator_skip
    aid = str(account_id)
    fid = int(fan_id)
    now = datetime.utcnow()
    async with get_session() as s:
        fan = await s.get(Fan, (aid, fid))
        if fan is not None:
            fan.is_muted = bool(muted)
            fan.updated_at = now
            if not muted and (fan.creator_check_status or "") == "model":
                fan.creator_check_status = "unmuted_override"
                fan.creator_check_at = now
            should_skip = bool(
                muted and (
                    (fan.source or "") == "creator_we_follow"
                    or (fan.creator_check_status or "") == "model"
                )
            )
        else:
            should_skip = False
    if muted and should_skip:
        await mark_muted_creator_skip(aid, fid, now=now)
    elif not muted:
        await clear_muted_creator_skip(aid, fid)
        latest = get_latest_job_for_account(aid)
        if latest is not None:
            for it in latest._items:
                if int(it.get("fan_id") or 0) == fid and it.get("verdict") == "muted":
                    it["verdict"] = "override"
                    it["muted_now"] = False
                    it["reason"] = "unmuted by operator (override saved)"
                    if latest.muted > 0:
                        latest.muted -= 1
                    latest.skipped_override += 1
    relay_cache.invalidate("list_chats", aid)
    relay_cache.invalidate("roster_count", aid)
