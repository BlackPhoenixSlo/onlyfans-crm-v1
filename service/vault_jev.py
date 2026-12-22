from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import math
import os
import threading
import time
from datetime import datetime
from typing import Any, TypedDict

import httpx

import llm_client
import llm_providers
import vault_jev_rules as rules

log = logging.getLogger("of-relay.vault_jev")

MODEL = "jev-1.14.0"
SYSTEM_ONE_PATH = "/v1/systemone"
EDGE = 1024
EDGE2 = 1568
EDGE_L = 1568
JPEG_QUALITY = 88
HEADERS = {"TypeSafe-Danger-Zone-Images": "true"}
PROVIDER = "typesafe"
PURPOSE = "vault_jev_flags"
# Jev 1.14: $0.042 per million input tokens, output free; in llm_client's cap unit (millicents).
MILLICENTS_PER_INPUT_TOKEN = 0.042 / 1e6 * 100 * 100
RESERVE_TOKENS = 20000
TIMEOUT_S = 90.0
MAX_RETRIES = 2

REG = {"breasts": "breasts", "crotch": "crotch", "butt": "butt"}
BARE = {"breasts": "a nipple or areola is visible", "crotch": "the labia / vulva are visible",
        "butt": "the butt cheeks are bare (a thong string between them does not cover them)", "anus": "the anus itself is visible"}


def state_opts(r):
    return {
        "bare": f"Its skin is on show: {BARE[r]}.",
        "sheer_covered": "Covered only by see-through lace, mesh or wet fabric; the skin or nipple shows through.",
        "sexy_covered": "Fully hidden by a bra, lingerie, thong, panties, bikini or bodysuit.",
        "normal_covered": "Fully hidden by everyday clothes: top, t-shirt, dress, shorts, jeans, hoodie, sportswear.",
        "hidden_not_worn": "No garment is on it, but a hand, arm, hair, sheet, object, or a blur/pixelation/emoji hides it.",
        "not_visible": ("You cannot see her butt at all: she faces the camera, or it is cropped out." if r == "butt" else
                        "You cannot see that part of her body at all: it is cropped out of the picture or on the far side of her body."),
    }


def rev(d): return dict(reversed(list(d.items())))


FEET = {
    "not_in_picture": "Her feet cannot be seen in the picture.",
    "bare": "Bare feet: toes or soles with nothing on them.",
    "socks": "Ankle or knee socks cover her feet.",
    "stockings_fishnets_nylons": "Stockings, fishnets, nylons, pantyhose or thigh-highs cover her feet.",
    "heels": "High heels (any kind, including clear platform stripper heels).",
    "other_shoes": "Sneakers, boots, flats, slippers or sandals.",
}


def N(s): return {"type": "noul", "instructions": s}


def Choice(instructions, criteria): return {"type": "choice", "instructions": instructions, "criteria": criteria}


Q = {
    "person_present": N("Is there a real person (not a screenshot, text or interface) in `photo`?"),
    "people_count": Choice(instructions="How many people are in `photo`?", criteria={
        "one": "Exactly one person.", "two_or_more": "Two or more people.", "none": "No person (screenshot, text, object)."}),
    "nipple_visible_a": N("Can you see a bare nipple or areola in `photo`, even a small slip at the edge of her top? A nipple under a bra, lace or fabric does not count."),
    "nipple_visible_b": N("Is any part of a nipple or areola uncovered (no fabric over it) and visible in `photo`, including in a mirror reflection?"),
    "nipple_through_fabric": N("Can you see a nipple or areola through sheer, lace, mesh or wet fabric in `photo`?"),
    "vulva_visible_a": N("Can you see bare labia or a bare vulva in `photo`?"),
    "vulva_visible_b": N("Is her genital area (labia / vulva) uncovered and visible in `photo`?"),
    "butt_cheeks_bare": N("Can you see bare butt cheeks in `photo`? A thong string between them still counts as bare."),
    "penetration": N("Is a toy, finger or other object inserted into her vagina or anus in `photo`?"),
    "penetration_b": N("Look at her vagina and anus in `photo`: is something (a finger, dildo, toy or object) inside either of them, not just touching or resting on it?"),
}
for r, name in REG.items():
    ins = f"In `photo`, what best describes the woman's {name}?"
    Q[f"{r}_state_a"] = Choice(instructions=ins, criteria=state_opts(r))
    if r in ("breasts", "crotch"):
        Q[f"{r}_state_b"] = Choice(instructions=f"Looking at `photo`, how is the woman's {name} shown?", criteria=rev(state_opts(r)))
Q.update({
    "added_text": Choice(instructions="Besides any small website address or username watermark, what has been added on top of `photo` in editing?", criteria={
        "caption_text": "Words or a sentence typed over the photo, a caption box, or a question/poll sticker.",
        "emoji_or_sticker_only": "Only emoji or stickers, no words.",
        "nothing_added": "Nothing added. A small 'OnlyFans.com/name' or username watermark alone counts as nothing."}),
    "watermark": N("Is there a small website address or username watermark in `photo`?"),
    "clothing_print_text": N("Is there writing printed on her clothing in `photo`?"),
    "censor_edit": N("Has part of her body in `photo` been blurred, pixelated or covered with an emoji or sticker?"),
    "toy": Choice(instructions="Is there a sex toy (dildo, vibrator, wand, butt plug) in `photo`? Everyday objects such as a phone, bottle, remote, hairbrush, makeup or stuffed animal are not sex toys.", criteria={
        "no_toy": "No sex toy.", "toy_visible_not_in_use": "A sex toy is visible but not touching her genitals or anus.",
        "toy_touching_or_inserted": "A sex toy is touching or inserted into her genitals or anus."}),
    "feet_detail_a": Choice(instructions="What is on the woman's feet in `photo`?", criteria=FEET),
    "feet_detail_b": Choice(instructions="Looking at her feet in `photo`, what are they wearing?", criteria=rev(FEET)),
    "feet_focus": N("Are her feet or soles the main subject of `photo`?"),
    "outfit": Choice(instructions="What is she wearing in `photo`?", criteria={
        "nude": "Nothing at all / fully nude.", "topless_with_bottoms": "No top: only panties, a thong, shorts, pants or a skirt.",
        "lingerie_or_bodysuit": "Lingerie: bra and panties, lace set, babydoll, bodysuit or teddy.", "swimwear": "A bikini or swimsuit.",
        "everyday_clothes": "Everyday clothes, gym clothes or a costume: top, dress, jeans, hoodie, leggings.",
        "sheet_or_towel": "Only a sheet or towel."}),
    "setting": Choice(instructions="Where was `photo` taken?", criteria={k: None for k in
        ["bedroom", "bathroom", "living_room", "kitchen", "outdoors", "car", "gym", "other"]}),
    "mirror_selfie": N("Is `photo` a mirror selfie (she photographs herself in a mirror)?"),
    "hair": Choice(instructions="How is her hair in `photo`?", criteria={
        "down": "Worn down / loose.", "ponytail_or_bun": "Ponytail or bun.", "braids": "Braided.",
        "covered_or_not_visible": "Covered or not visible."}),
    "self_touch": N("Is she touching her own breasts, crotch or butt in a sexy way in `photo`?"),
    "legs_spread": N("Are her legs spread open toward the camera in `photo`?"),
    "mouth_tease": N("Is she teasing with her mouth in `photo` (tongue out, biting lip, finger at mouth)?"),
    "topless": N("Is the woman in `photo` wearing nothing on her upper body (no bra, no top), even if her hands or hair cover her breasts?"),
    "see_through": N("Is she wearing sheer, lace, mesh, fishnet or wet fabric that clearly shows her skin underneath in `photo`?"),
    "pulling_clothes": N("In `photo`, is she pulling, lifting or moving a garment (strap, waistband, top, panties) to reveal more skin?"),
    "tongue_out": N("In `photo`, is her tongue out?"),
    "smiling": N("Is the woman smiling in `photo`?"),
    "jewelry": N("Is she wearing visible jewelry (necklace, earrings, rings, bracelet, piercing) in `photo`?"),
    "phone_visible": N("Is a phone visible in `photo`?"),
    "pose": Choice(instructions="What is her pose in `photo`?", criteria={
        "standing": "Standing.", "sitting": "Sitting.", "kneeling": "Kneeling.", "lying_on_back": "Lying on her back.",
        "lying_on_stomach": "Lying on her stomach.", "lying_on_side": "Lying on her side.",
        "all_fours_or_bent_over": "On all fours or bent over.", "close_up_no_pose": "A close-up; the pose cannot be told."}),
    "framing": Choice(instructions="How much of her body does `photo` show?", criteria={
        "face_close_up": "Mostly her face.", "face_and_chest": "Face down to the chest.", "upper_body": "Head to waist.",
        "most_of_body": "Head to thighs or knees.", "full_body": "Head to feet.",
        "body_part_close_up": "A close-up of one body part, face out of shot.",
        "body_no_face": "Torso and/or legs with the face cropped out, wider than one body part."}),
    "face_visible": Choice(instructions="How much of the woman's face can you see in `photo`?", criteria={
        "full_face": "Her face is clearly visible: both eyes and her mouth.",
        "partial_face": "Only part of her face: cropped, side profile edge, or covered by a phone, hair or hand.",
        "no_face": "Her face is not in the picture or is completely hidden."}),
    "facing": Choice(instructions="Which way is the front of her body turned relative to the camera in `photo`?", criteria={
        "toward_camera": "The front of her body faces the camera.", "side": "Her body is side-on to the camera.",
        "away": "Her back is to the camera."}),
    "looking_at_camera": N("Is she looking straight into the camera in `photo`?"),
    "breasts_focus": N("Are her breasts a main subject of `photo`?"),
    "butt_focus": N("Is her butt a main subject of `photo`?"),
    "crotch_focus": N("Is her crotch / pussy area a main subject of `photo`?"),
    "wears_heels": N("Is she wearing high heels in `photo`?"),
    "wears_stockings_or_fishnets": N("Is she wearing stockings, thigh-highs, fishnets, nylons or pantyhose on her legs in `photo`?"),
    "wears_socks": N("Is she wearing ankle or knee socks in `photo`?"),
    "bare_toes_visible": N("Can you see her bare toes in `photo`?"),
    "soles_visible": N("Are the soles of her feet (bare or in socks) turned toward the camera in `photo`?"),
    "feet_in_water": N("Are her feet in water (bath, pool, sea) in `photo`?"),
    "multi_panel": N("Is `photo` a collage: several photos combined into one image or a split screen?"),
})

LANE_Q = ["nipple_visible_a", "nipple_visible_b", "vulva_visible_a", "vulva_visible_b", "breasts_state_a", "breasts_state_b",
          "crotch_state_a", "crotch_state_b", "penetration", "penetration_b", "topless", "nipple_through_fabric"]
Q2 = {k: Q[k] for k in LANE_Q}


def names(st): return ", ".join(f"`{k}`" for k in st)


def crop_questions(st, mode="lower"):
    n = names(st)
    any_ = "in `photo`" if list(st) == ["photo"] else f"in any of the images {n} (the crops are zoomed parts of `full_photo`)"
    q = {"vulva_visible_a": N(f"Can you see bare labia or a bare vulva {any_}?"),
         "vulva_visible_b": N(f"Is her genital area (labia / vulva) uncovered and visible {any_}?")}
    if not mode.startswith("lower"):
        raise ValueError("only pass L 'lower' is ported")
    return q


def _open_rgb(data: bytes):
    from PIL import Image as PImage
    return PImage.open(io.BytesIO(data)).convert("RGB")


def shrink(data: bytes, edge: int = EDGE) -> bytes:
    from PIL import Image as PImage
    im = _open_rgb(data); w, h = im.size
    k = max(edge / max(w, h), 280 / min(w, h)); k = min(k, 1568 / max(w, h), 1.0 if min(w, h) >= 280 else 9)
    b = io.BytesIO(); im.resize((max(1, round(w * k)), max(1, round(h * k))), PImage.LANCZOS).save(b, "JPEG", quality=JPEG_QUALITY); return b.getvalue()


def enc(im, edge: int = EDGE_L) -> bytes:
    from PIL import Image as PImage
    w, h = im.size; k = min(edge / max(w, h), 1.0)
    b = io.BytesIO(); im.resize((max(1, round(w * k)), max(1, round(h * k))), PImage.LANCZOS).save(b, "JPEG", quality=JPEG_QUALITY); return b.getvalue()


def crops(data: bytes, mode: str = "lower"):
    im = _open_rgb(data); w, h = im.size; port = h >= w; L = h if port else w
    def cut(a, b): return im.crop((0, round(a * L), w, round(b * L))) if port else im.crop((round(a * L), 0, round(b * L), h))
    if mode != "lower":
        raise ValueError("only pass L 'lower' is ported")
    parts = {"lower_part": cut(.4, 1.0)} if port else {"left_part": cut(0, .6), "right_part": cut(.4, 1.0)}
    return {"full_photo": im, **parts}


def spec() -> dict[str, Any]:
    def one(q):
        c = q.get("criteria")
        return {"type": q["type"], "instructions": q["instructions"],
                "criteria": None if c is None else [[k, v] for k, v in c.items()]}
    port = {"full_photo": 0, "lower_part": 0}
    land = {"full_photo": 0, "left_part": 0, "right_part": 0}
    return {"model": MODEL, "edge": EDGE, "edge2": EDGE2, "edge_l": EDGE_L, "quality": JPEG_QUALITY,
            "headers": HEADERS,
            "Q": [[k, one(v)] for k, v in Q.items()], "Q2": [[k, one(v)] for k, v in Q2.items()],
            "L_portrait": [[k, one(v)] for k, v in crop_questions(port).items()],
            "L_landscape": [[k, one(v)] for k, v in crop_questions(land).items()]}


# Optional NudeNet: runs when NUDENET_640M_PATH + onnxruntime/nudenet are installed;
# otherwise Jev-only mode runs cleanly with scores=None (conservative paid settle on review).
NUDENET_PATH_ENV = "NUDENET_640M_PATH"
NUDENET_MD5 = "d04bbbd55428dc307b379ae1dfa55314"
NUDENET_RES = 640

_nn_load_lock = threading.Lock()
_nn_gate: asyncio.Semaphore | None = None
_nn_det: Any = None
_nn_err: str | None = None


class NudeNetUnavailable(Exception):
    pass


def _load_detector() -> Any:
    global _nn_det, _nn_err
    if _nn_det is not None:
        return _nn_det
    if _nn_err is not None:
        raise NudeNetUnavailable(_nn_err)
    with _nn_load_lock:
        if _nn_det is not None:
            return _nn_det
        if _nn_err is not None:
            raise NudeNetUnavailable(_nn_err)
        try:
            path = (os.environ.get(NUDENET_PATH_ENV) or "").strip()
            if not path:
                raise NudeNetUnavailable(f"{NUDENET_PATH_ENV} is not set")
            if not os.path.isfile(path):
                raise NudeNetUnavailable(f"NudeNet weights not found at {path}")
            md5 = hashlib.md5()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    md5.update(chunk)
            if md5.hexdigest() != NUDENET_MD5:
                raise NudeNetUnavailable(f"NudeNet weights md5 {md5.hexdigest()} != {NUDENET_MD5}")
            import onnxruntime
            from nudenet import NudeDetector
            so = onnxruntime.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            det = NudeDetector.__new__(NudeDetector)
            det.onnx_session = onnxruntime.InferenceSession(path, sess_options=so,
                                                            providers=["CPUExecutionProvider"])
            det.input_width = det.input_height = NUDENET_RES
            det.input_name = det.onnx_session.get_inputs()[0].name
            _nn_det = det
            return det
        except NudeNetUnavailable as e:
            _nn_err = str(e)
        except Exception as e:  # noqa: BLE001
            _nn_err = f"NudeNet failed to load: {type(e).__name__}: {e}"[:300]
        raise NudeNetUnavailable(_nn_err)


def nudenet_status() -> tuple[bool, str]:
    try:
        _load_detector()
        return True, ""
    except NudeNetUnavailable as e:
        return False, str(e)


async def nudenet_ready() -> tuple[bool, str]:
    if _nn_det is not None:
        return True, ""
    if _nn_err is not None:
        return False, _nn_err
    return await asyncio.to_thread(nudenet_status)


def _detect_sync(data: bytes) -> dict[str, float]:
    import cv2
    import numpy as np
    det = _load_detector()
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("NudeNet could not decode the still")
    acc: dict[str, float] = {}
    for d in det.detect(im):
        acc[d["class"]] = max(acc.get(d["class"], 0), round(float(d["score"]), 3))
    return acc


async def nudenet_scores_optional(data: bytes) -> dict[str, float] | None:
    ready, _ = await nudenet_ready()
    if not ready:
        return None
    global _nn_gate
    if _nn_gate is None:
        _nn_gate = asyncio.Semaphore(1)
    async with _nn_gate:
        return await asyncio.to_thread(_detect_sync, data)


class TypeSafeHTTPError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"TypeSafe HTTP {status}: {detail}")
        self.status = int(status)
        self.detail = str(detail)


async def _api_key(account_id: str | None) -> str:
    prov = llm_providers.PROVIDERS.get(PROVIDER)
    if prov is None:
        return ""
    try:
        if account_id:
            return await llm_client._tenant_api_key(str(account_id), prov, purpose=PURPOSE)
        return os.environ.get(prov.api_key_env, "").strip()
    except Exception:  # noqa: BLE001
        return ""


async def has_key(account_id: str | None) -> bool:
    return bool(await _api_key(account_id))


def _build_multipart_request(
    state: dict[str, bytes],
    qs: dict[str, dict],
    *,
    model: str = MODEL,
) -> tuple[dict[str, Any], list[tuple[str, tuple[str | None, bytes, str]]]]:
    """Build TypeSafe System One multipart payload matching `typesafe_sdk`:
    JSON `request` part with `<image:...>` references in `state` + `assets`
    pointing to raw `asset-<i>` JPEG parts (never inline base64 in `state`)."""
    state_refs: dict[str, str] = {}
    assets: dict[str, dict[str, str]] = {}
    image_parts: list[tuple[str, tuple[str | None, bytes, str]]] = []
    for i, (k, img_bytes) in enumerate(state.items()):
        ref = f"<image:{i:032x}>"
        part = f"asset-{i}"
        state_refs[k] = ref
        assets[ref] = {"type": "image", "part": part}
        image_parts.append((part, (part, img_bytes, "image/jpeg")))
    body: dict[str, Any] = {
        "state": state_refs,
        "model": model,
        "questions": qs,
        "assets": assets,
    }
    req_bytes = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    files: list[tuple[str, tuple[str | None, bytes, str]]] = [
        ("request", (None, req_bytes, "application/json")),
        *image_parts,
    ]
    return body, files


async def _ask(key: str, state: dict[str, bytes], qs: dict[str, dict]) -> dict[str, Any]:
    prov = llm_providers.PROVIDERS[PROVIDER]
    url = f"{prov.base_url.rstrip('/')}{SYSTEM_ONE_PATH}"
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        **HEADERS,
    }
    _, files = _build_multipart_request(state, qs, model=MODEL)
    resp = None
    async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
        for attempt in range(MAX_RETRIES + 1):
            try:
                resp = await client.post(url, headers=headers, files=files)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                break
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                raise
    if resp is None:
        raise RuntimeError("no response from TypeSafe")
    if resp.status_code >= 400:
        raise TypeSafeHTTPError(resp.status_code, resp.text[:300])
    out = resp.json()
    if not isinstance(out, dict):
        raise ValueError("Jev returned non-object JSON")
    missing = [q for q in qs if q not in (out.get("answers") or {})]
    if missing:
        raise ValueError(f"Jev answered without {missing[:3]}")
    return out


def _tokens(resp: dict[str, Any]) -> int:
    return int(((resp.get("usage") or {}).get("input_tokens")) or 0)


def cost_millicents(tokens_in: int) -> int:
    return math.ceil(tokens_in * MILLICENTS_PER_INPUT_TOKEN - 1e-9) if tokens_in > 0 else 0


class JevResult(TypedDict, total=False):
    ok: bool
    status: str
    call_failed: bool
    blob: dict[str, Any]
    detail: str
    cost_millicents: int
    tok: int


_KEY_HTTP = {401: "key_invalid", 403: "key_invalid", 402: "key_no_credit"}
KEY_ERROR_KIND = {"no_key": "missing", "key_invalid": "invalid", "key_no_credit": "no_credit"}


def _failed(e: BaseException) -> str:
    if isinstance(e, TypeSafeHTTPError):
        if e.status == 400 and rules.REJECT_TEXT[1] in str(e):
            return rules.REJECTED
        return _KEY_HTTP.get(e.status, "error")
    return "error"


async def preflight(account_id: str | None = None) -> JevResult | None:
    if not await _api_key(account_id):
        return JevResult(ok=False, status="no_key", detail="no TYPESAFE_API_KEY", cost_millicents=0, tok=0)
    return None


FRAME_CONCURRENCY = 6
MIN_L_EDGE = 280


def _crops_big_enough(st: dict[str, bytes]) -> bool:
    from PIL import Image as PImage
    return all(min(PImage.open(io.BytesIO(b)).size) >= MIN_L_EDGE for b in st.values())


async def _gather_all(coros: list[Any]) -> list[Any]:
    return await asyncio.gather(*coros, return_exceptions=True)


def _raise_first(out: list[Any]) -> None:
    for x in out:
        if isinstance(x, BaseException):
            raise x


async def _settled(coros: list[Any]) -> list[Any]:
    out = await _gather_all(coros)
    _raise_first(out)
    return out


async def run(account_id: str, data: bytes) -> JevResult:
    from PIL import Image as PImage

    refusal = await preflight(account_id)
    if refusal is not None:
        return refusal
    key = await _api_key(account_id)
    try:
        px = list(PImage.open(io.BytesIO(data)).size)
    except Exception as e:  # noqa: BLE001
        return JevResult(ok=False, status="error", detail=f"unreadable still: {type(e).__name__}: {e}"[:300],
                         cost_millicents=0, tok=0)

    try:
        hold = await llm_client.reserve_external(
            account_id, PROVIDER, MODEL, cost_millicents(RESERVE_TOKENS), purpose=PURPOSE,
            request={"questions": len(Q), "edges": [EDGE, EDGE2, EDGE_L], "px": px})
    except llm_client.LLMCapExceeded as e:
        return JevResult(ok=False, status="capped", detail=str(e), cost_millicents=0, tok=0)

    rec: dict[str, Any] = {}
    passes: list[str] = []
    skipped: dict[str, str] = {}
    tok = 0
    t0 = time.monotonic()
    try:
        async def p1() -> None:
            nonlocal tok
            r = await _ask(key, {"photo": await asyncio.to_thread(shrink, data, EDGE)}, Q)
            rec["resp"] = r; passes.append("1"); tok += _tokens(r)

        async def followup(p: str, state: dict[str, bytes], questions: dict[str, dict]) -> None:
            nonlocal tok
            try:
                r = await _ask(key, state, questions)
            except Exception as e:
                if _failed(e) != rules.REJECTED:
                    raise
                skipped[f"{p}s"] = "rejected"
                return
            rec[rules.RESP[p]] = r
            passes.append(p)
            tok += _tokens(r)

        _, scores = await _settled([p1(), nudenet_scores_optional(data)])
        d = rules.derive8(rec)
        if d["need2"]:
            await followup("2", {"photo": await asyncio.to_thread(shrink, data, EDGE2)}, Q2)
            d = rules.derive8(rec)
        if d["needL"]:
            def _crop_state() -> dict[str, bytes]:
                return {k: enc(v, EDGE_L) for k, v in crops(data, "lower").items()}
            st = await asyncio.to_thread(_crop_state)
            if _crops_big_enough(st):
                await followup("L", st, crop_questions(st, "lower"))
            else:
                skipped["Ls"] = "small"
        d = rules.final(rec, scores)
    except Exception as e:  # noqa: BLE001
        actual = cost_millicents(tok)
        await hold.done(actual, tokens_in=tok, ok=False, error=f"{type(e).__name__}: {e}"[:300],
                        latency_ms=int((time.monotonic() - t0) * 1000))
        log.warning("vault_jev failed account=%s passes=%s: %s", account_id, passes, type(e).__name__)
        return _failure(e, actual, tok)
    actual = cost_millicents(tok)
    await hold.done(actual, tokens_in=tok, ok=True, latency_ms=int((time.monotonic() - t0) * 1000),
                    response=f"lane5={d['lane5']} passes={','.join(passes)}")
    b = rules.blob(d, scores, passes=passes, tok=tok, px=px, at=datetime.utcnow().isoformat(),
                   answers=rules.overlay(rec, d))
    b.update(skipped)
    return JevResult(ok=True, status="ok", blob=b, cost_millicents=actual, tok=tok)


async def run_video(account_id: str, frames: list[bytes], *, src: str = "frames", review: str | None = None,
                    nbytes: int = 0) -> JevResult:
    from PIL import Image as PImage

    refusal = await preflight(account_id)
    if refusal is not None:
        return refusal
    key = await _api_key(account_id)
    try:
        if not frames:
            raise ValueError("no frames")
        px = [list(PImage.open(io.BytesIO(f)).size) for f in frames]
    except Exception as e:  # noqa: BLE001
        return JevResult(ok=False, status="error", detail=f"unreadable frame: {type(e).__name__}: {e}"[:300],
                         cost_millicents=0, tok=0)
    try:
        hold = await llm_client.reserve_external(
            account_id, PROVIDER, MODEL, cost_millicents(RESERVE_TOKENS * len(frames)), purpose=PURPOSE,
            request={"questions": len(Q), "frames": len(frames), "src": src, "px": px[0]})
    except llm_client.LLMCapExceeded as e:
        return JevResult(ok=False, status="capped", detail=str(e), cost_millicents=0, tok=0)

    sem = asyncio.Semaphore(FRAME_CONCURRENCY)
    tok = 0
    packs: list[dict[str, Any]] = [{"px": p} for p in px]
    recs: list[dict[str, Any]] = [{} for _ in frames]
    refused: list[BaseException] = []

    async def ask(i: int, p: str, state: dict[str, bytes], qs: dict[str, dict]) -> None:
        nonlocal tok
        async with sem:
            if refused:
                raise refused[0]
            try:
                r = await _ask(key, state, qs)
            except Exception as e:
                status = _failed(e)
                if p != "1" and status == rules.REJECTED:
                    packs[i][f"{p}s"] = "rejected"
                    return
                if status in KEY_ERROR_KIND:
                    refused.append(e)
                raise
        tok += _tokens(r)
        packs[i][p] = rules.pack(r["answers"], rules.ORDER[p])
        recs[i][rules.RESP[p]] = {"answers": rules.unpack(packs[i][p], rules.ORDER[p])}

    async def p1(i: int) -> None:
        await ask(i, "1", {"photo": await asyncio.to_thread(shrink, frames[i], EDGE)}, Q)

    async def p2(i: int) -> None:
        await ask(i, "2", {"photo": await asyncio.to_thread(shrink, frames[i], EDGE2)}, Q2)

    async def pl(i: int) -> None:
        def _crop_state() -> dict[str, bytes]:
            return {k: enc(v, EDGE_L) for k, v in crops(frames[i], "lower").items()}
        st = await asyncio.to_thread(_crop_state)
        if not _crops_big_enough(st):
            packs[i]["Ls"] = "small"
            return
        await ask(i, "L", st, crop_questions(st, "lower"))

    t0 = time.monotonic()
    try:
        got = await _gather_all([*(p1(i) for i in range(len(frames))), *(nudenet_scores_optional(f) for f in frames)])
        full_reads, scores_all = got[:len(frames)], got[len(frames):]
        rejected = {i for i, value in enumerate(full_reads)
                    if isinstance(value, BaseException) and _failed(value) == rules.REJECTED}
        if refused:
            raise refused[0]
        if len(rejected) == len(frames):
            _raise_first(full_reads)
        kept = [i for i in range(len(frames)) if i not in rejected]
        _raise_first([*(full_reads[i] for i in kept), *scores_all])
        kept_recs = [recs[i] for i in kept]
        await _settled([p2(kept[i]) for i in rules.video_targets(kept_recs, "need2")])
        await _settled([pl(kept[i]) for i in rules.video_targets(kept_recs, "needL")])
        recs, packs, px = kept_recs, [packs[i] for i in kept], [px[i] for i in kept]
        scores: list[dict[str, float] | None] = [
            ({c: scores_all[i].get(c, 0) for c in rules.NN} if isinstance(scores_all[i], dict) else None)
            for i in kept
        ]
        ds, top = rules.video_final(recs, scores)
    except Exception as e:  # noqa: BLE001
        actual = cost_millicents(tok)
        await hold.done(actual, tokens_in=tok, ok=False, error=f"{type(e).__name__}: {e}"[:300],
                        latency_ms=int((time.monotonic() - t0) * 1000))
        log.warning("vault_jev video failed account=%s frames=%s: %s", account_id, len(frames), type(e).__name__)
        return _failure(e, actual, tok)
    passes = [p for p in rules.ORDER if any(p in f for f in packs)]
    for f, d, s in zip(packs, ds, scores):
        f["nn"] = [s[c] for c in rules.NN] if s is not None else None
        f["lane5"] = d["lane5"]
    actual = cost_millicents(tok)
    await hold.done(actual, tokens_in=tok, ok=True, latency_ms=int((time.monotonic() - t0) * 1000),
                    response=f"lane5={ds[top]['lane5']} frame={top}/{len(frames)} src={src} passes={','.join(passes)}")
    b = rules.video_blob(ds, top, recs, scores, frames=packs, passes=passes, tok=tok, px=px,
                         at=datetime.utcnow().isoformat(), src=src,
                         review=review or ("few_frames" if rejected else None), nbytes=nbytes)
    return JevResult(ok=True, status="ok", blob=b, cost_millicents=actual, tok=tok)


def _failure(e: Exception, actual: int, tok: int) -> JevResult:
    return JevResult(ok=False, status=_failed(e), detail=f"{type(e).__name__}: {e}"[:300],
                     cost_millicents=actual, tok=tok, call_failed=True)


def merge(prev: dict[str, Any], res: JevResult, now: datetime) -> dict[str, Any]:
    out = dict(prev)
    if res.get("ok"):
        out[rules.JEV_KEY] = res["blob"]
    elif res.get("status") != "capped":
        old = prev.get(rules.JEV_KEY) if isinstance(prev.get(rules.JEV_KEY), dict) else {}
        out[rules.JEV_KEY] = rules.keep_reject(prev, {
            **old, "v": old.get("v", rules.VERSION), "status": res.get("status"),
            "error": str(res.get("detail") or "")[:200], "failed_at": now.isoformat(),
        })
    return out
