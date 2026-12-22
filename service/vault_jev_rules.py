# Port of the owner-accepted bench config: do not tune here, a rule change is a new bench session.
from __future__ import annotations

from typing import Any

from sqlalchemy import case, func, literal

VERSION = "v8+nn.10"
JEV_KEY = "_jev"
HELD = "fetch_failed"
GAVE_UP = "jev_gave_up"
REJECTED = "jev_rejected"
REJECT_TEXT = ("TypeSafeBadRequestError", "Invalid image")
RETRY_WAIT = "jev_retry_wait"
JEV_CAPPED = "jev_capped"
JEV_KINDS = ("photo", "video")
VIDEO_VERSION = "jv1"


def P(a, q):
    x = a[q]
    return x["noul"] if x["type"] == "noul" else x["probabilities"]


def avgp(a, qs):
    ps = [P(a, q) for q in qs if q in a]
    if isinstance(ps[0], float):
        return sum(ps) / len(ps)
    return {k: sum(p.get(k, 0) for p in ps) / len(ps) for k in ps[0]}


NOUL_OF = {"breasts": ["nipple_visible_a", "nipple_visible_b"],
           "crotch": ["vulva_visible_a", "vulva_visible_b"], "butt": ["butt_cheeks_bare"]}
NOULS = ["person_present", "watermark", "clothing_print_text", "censor_edit", "self_touch", "legs_spread",
         "mouth_tease", "feet_focus", "nipple_through_fabric", "butt_cheeks_bare", "topless", "see_through",
         "pulling_clothes", "tongue_out", "smiling", "jewelry", "phone_visible", "looking_at_camera",
         "breasts_focus", "butt_focus", "crotch_focus", "face_focus", "wears_heels",
         "wears_stockings_or_fishnets", "wears_socks", "bare_toes_visible", "soles_visible", "feet_in_water",
         "multi_panel", "sharp_and_well_lit", "mirror_selfie"]
CHOICES = ["people_count", "added_text", "toy", "outfit", "outfit_color", "setting", "hair", "pose", "framing",
           "face_visible", "facing"]
PAID = ("$10", "$50", "$100")


FREE = ("mass", "implied", "lingerie")
CFG = dict(pen_y=.70, pen_n=.62, topless_vote=True, nude_rule="residual", nude_t=.2, resid_t=.10, probe_twb=9,
           prec="pen", crotch_pb=.5, low_trig=True, low_y=.5, low_rev=.35, band=0, avg2=False, breasts_nn=.35,
           crotch_nn=.35, clothes_v=None)
COVERED = ("sexy_covered", "normal_covered", "sheer_covered")
NN_D33 = {"t": .35, "cls": ["FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED"]}
NN_D34 = {**NN_D33, "promote": {"tG": .50, "tB": .40, "gmax": .30}}
CUTS = {'butt_bare': 0.35, 'nipple_through_fabric': 0.8, 'topless': 0.65, 'see_through': 0.5, 'watermark': 0.5,
        'censor_edit': 0.75, 'multi_panel': 0.5, 'wears_heels': 0.5, 'wears_stockings_or_fishnets': 0.85,
        'wears_socks': 0.6, 'bare_toes_visible': 0.55, 'soles_visible': 0.4, 'feet_in_water': 0.7,
        'feet_focus': 0.4, 'looking_at_camera': 0.4, 'smiling': 0.6, 'tongue_out': 0.6, 'mouth_tease': 0.45,
        'breasts_focus': 0.8, 'butt_focus': 0.85, 'crotch_focus': 0.7, 'self_touch': 0.4, 'legs_spread': 0.65,
        'pulling_clothes': 0.65, 'jewelry': 0.55, 'phone_visible': 0.75, 'mirror_selfie': 0.9,
        'person_present': 0.5}


def lane_rule(a, d, cfg, p1=False):
    band = cfg.get("band", 0) if p1 else 0
    for r in ("breasts", "crotch"):
        st = avgp(a, [f"{r}_state_a", f"{r}_state_b"]); n = avgp(a, NOUL_OF[r]); pb = st["bare"]
        d[r] = max(st, key=st.get)
        v = "y" if (pb >= (cfg["crotch_pb"] if r == "crotch" else .5) + band or n >= .65 + band) else ("n" if (pb <= .2 and n <= cfg.get(r + "_nn", .35)) else "unsure")
        if v == "y" and r == "crotch" and cfg.get("clothes_v") and a["outfit"]["choice"] == "everyday_clothes" \
                and not (max(st, key=st.get) == "bare" and n >= cfg["clothes_v"]): v = "unsure"
        if v == "unsure" and r == "breasts" and cfg["topless_vote"]:
            t = P(a, "topless")
            if t <= .10 and n <= .45 and pb <= .25: v = "n"
        d[r + "_bare"] = v; d[r + "_pb"], d[r + "_n"] = round(pb, 2), round(n, 2)
    pp = avgp(a, [q for q in ("penetration", "penetration_b") if q in a]); d["penetration_p"] = round(pp, 2)
    d["penetration"] = "y" if pp >= cfg["pen_y"] + band else ("n" if pp <= cfg["pen_n"] - band else "unsure")
    nf, cen = P(a, "nipple_through_fabric"), P(a, "censor_edit")
    if d["penetration"] == "y": lane = "$100"
    elif cfg["prec"] in (True, "pen") and d["penetration"] == "unsure": lane = "review"
    elif d["crotch_bare"] == "y": lane = "$50"
    elif cfg["prec"] in (True, "crotch") and d["crotch_bare"] == "unsure": lane = "review"
    elif d["breasts_bare"] == "y": lane = "$10"
    elif "unsure" in (d["breasts_bare"], d["crotch_bare"], d["penetration"]): lane = "review"
    elif "hidden_not_worn" in (d["breasts"], d["crotch"], d["butt"]) or cen >= .65: lane = "implied"
    elif {"sexy_covered", "sheer_covered"} & {d["breasts"], d["crotch"], d["butt"]} or nf >= .65: lane = "lingerie"
    else: lane = "mass"
    if lane == "mass" and (nf > .35 or a["toy"]["choice"] != "no_toy"): lane = "review"
    return lane


def mix(x, y):
    if "noul" in x: return {**y, "noul": (x["noul"] + y["noul"]) / 2}
    pr = {k: (x["probabilities"][k] + y["probabilities"][k]) / 2 for k in y["probabilities"]}
    return {**y, "probabilities": pr, "choice": max(pr, key=pr.get)}


def derive8(rec, cfg=None):
    cfg = {**CFG, **(cfg or {})}
    a = rec["resp"]["answers"]; d = {}
    st = avgp(a, ["butt_state_a"]); d["butt"] = max(st, key=st.get)
    nb = P(a, "butt_cheeks_bare") if "butt_cheeks_bare" in a else 0; pbb = st["bare"]
    d["butt_bare"] = "y" if (pbb >= .5 or nb >= .65) else ("n" if (pbb <= .2 and nb <= .35) else "unsure")
    nude = a["outfit"]["probabilities"]["nude"]
    lane = lane_rule(a, d, cfg, p1=True)
    if lane in FREE and nude >= cfg["nude_t"]: lane = "review"
    d["lane1"] = lane; d["pass2"] = False
    d["need2"] = lane == "review" or (lane in FREE and a["outfit"]["probabilities"]["topless_with_bottoms"] >= cfg["probe_twb"])
    if d["need2"] and "resp2" in rec:
        a2 = rec["resp2"]["answers"]; a2 = {q: mix(a[q], x) for q, x in a2.items()} if cfg.get("avg2") else a2
        d2 = {"butt": d["butt"]}; lane = lane_rule({**a, **a2}, d2, cfg)
        if lane in FREE and nude >= cfg["nude_t"] and (cfg["nude_rule"] == "always" or d2["crotch_n"] >= cfg["resid_t"]): lane = "review"
        d.update(d2); d["pass2"] = True
    d["needL"] = bool(cfg["low_trig"]) and lane == "$10" and (d["crotch"] not in COVERED or d["crotch_n"] >= .3)
    d["passL"] = False
    if d["needL"] and "respL" in rec:
        al = rec["respL"]["answers"]; v = (al["vulva_visible_a"]["noul"] + al["vulva_visible_b"]["noul"]) / 2; d["low_v"] = round(v, 2); d["passL"] = True
        if v >= cfg["low_y"]: lane = "$50"
        elif v >= cfg["low_rev"]: lane = "review"
    d["lane"] = lane; d["lane5"] = lane if lane in PAID or lane == "review" else "free"
    for q in CHOICES:
        if q in a: d[q] = a[q]["choice"]
    d["needT"] = bool(cfg.get("toy2")) and a["toy"]["probabilities"]["no_toy"] < cfg["toy2"]
    if d["needT"] and "respT" in rec: d["toy"] = rec["respT"]["answers"]["toy"]["choice"]
    d["P"] = {q: P(a, q) for q in NOULS if q in a}; d["P"]["butt_bare"] = max(pbb, nb)
    for q, p in d["P"].items(): d[q] = "y" if p >= cfg.get("cuts", CUTS).get(q, .5) else "n"
    fd = avgp(a, ["feet_detail_a", "feet_detail_b"]); d["feet_detail"] = max(fd, key=fd.get)
    d["text_any"] = "y" if d["added_text"] != "nothing_added" else "n"
    d["toy_any"] = "y" if d["toy"] != "no_toy" else "n"
    d["feet_any"] = "y" if d["feet_detail"] != "not_in_picture" else "n"
    collapse(d)
    return d


COLLAPSE = {
    "face_in_photo": ("face_visible", {"full_face": "y", "partial_face": "y", "no_face": "n"}),
    "framing3": ("framing", {"face_close_up": "face_upper", "face_and_chest": "face_upper", "upper_body": "face_upper", "most_of_body": "wide",
                             "full_body": "wide", "body_part_close_up": "no_face_body", "body_no_face": "no_face_body"}),
    "setting_bathroom": ("setting", {"bathroom": "y", "bedroom": "n", "living_room": "n", "kitchen": "n", "outdoors": "n", "car": "n", "gym": "n", "other": "n"}),
    "back_to_camera": ("facing", {"away": "y", "side": "n", "toward_camera": "n"}),
    "feet_detail5": ("feet_detail", {"heels": "shoes", "other_shoes": "shoes"}),
    "pose4": ("pose", {"sitting": "sitting_or_kneeling", "kneeling": "sitting_or_kneeling", "lying_on_back": "lying_or_all_fours",
                       "lying_on_stomach": "lying_or_all_fours", "lying_on_side": "lying_or_all_fours", "all_fours_or_bent_over": "lying_or_all_fours"}),
    "hair3": ("hair", {"ponytail_or_bun": "up", "braids": "up"}),
    "toy_on_genitals": ("toy", {"toy_touching_or_inserted": "y", "toy_visible_not_in_use": "n", "no_toy": "n"}),
}


def collapse(x):
    for new, (src, m) in COLLAPSE.items():
        v = x.get(src)
        if v not in (None, "?", "na"): x[new] = m.get(v, v)


def nn_veto(d, x, nn=NN_D34):
    if x is None: d["nn"] = None; return
    d["nn"] = max(x.get(c, 0) for c in nn["cls"]); d["nnB"] = x.get("FEMALE_BREAST_EXPOSED", 0); d["nnG"] = x.get("FEMALE_GENITALIA_EXPOSED", 0)
    if d["lane5"] == "free" and d["nn"] >= nn["t"]: d["lane"] = d["lane5"] = "review"; d["nn_veto"] = True
    pr = nn.get("promote")
    if pr and d["lane"] == "review" and d.get("penetration") != "unsure":
        if d["nnG"] >= pr["tG"]: d["lane"] = d["lane5"] = "$50"; d["nn_promote"] = True
        elif d["nnB"] >= pr["tB"] and d["nnG"] < pr.get("gmax", .30): d["lane"] = d["lane5"] = "$10"; d["nn_promote"] = True


SETTLE_MODE = "nn.10"


def settle(d, mode=SETTLE_MODE):
    if d["lane"] != "review": return
    g = (d.get("nnG") or 0) >= .5
    t = float(mode[2:])
    if d.get("nn") is not None and (d.get("nnB") or 0) < t and (d.get("nnG") or 0) < t and d.get("penetration") != "unsure":
        d["lane"] = "lingerie"; d["lane5"] = "free"; d["settled"] = mode; return
    t = "$100" if d.get("penetration") == "unsure" else ("$50" if (d.get("crotch_bare") in ("y", "unsure") or g) else "$10")
    d["lane"] = d["lane5"] = t; d["settled"] = mode


def final(rec: dict[str, Any], scores: dict[str, float] | None) -> dict[str, Any]:
    d = derive8(rec)
    nn_veto(d, scores)
    settle(d)
    return d


_TAG_KEYS = (*[q for q in CHOICES], "feet_detail", "text_any", "toy_any", "feet_any", *COLLAPSE)
FACT_CHOICES = ("toy", "outfit", "people_count", "face_visible", "setting")


def overlay(rec: dict[str, Any], d: dict[str, Any]) -> dict[str, Any]:
    a = rec["resp"]["answers"]
    return {**a, **rec["resp2"]["answers"]} if "resp2" in rec and d.get("need2") else a


def blob(d: dict[str, Any], scores: dict[str, float] | None, *, passes: list[str], tok: int,
         px: list[int], at: str, answers: dict[str, Any]) -> dict[str, Any]:
    tags = {k: d[k] for k in _TAG_KEYS if k in d}
    tags.update({q: d[q] for q in d["P"]})
    nn_val = (
        {"B": scores.get("FEMALE_BREAST_EXPOSED", 0), "G": scores.get("FEMALE_GENITALIA_EXPOSED", 0)}
        if scores is not None else None
    )
    return {
        "v": VERSION, "status": "ok",
        "lane5": d["lane5"], "lane": d["lane"], "settled": d.get("settled") or False,
        "breasts_bare": d["breasts_bare"], "crotch_bare": d["crotch_bare"], "penetration": d["penetration"],
        "state": {r: d[r] for r in ("breasts", "crotch", "butt") if r in d},
        "nn": nn_val,
        "feet_subject": d["P"].get("feet_focus"),
        "tags": tags, "P": dict(d["P"]), "passes": list(passes), "tok": int(tok), "px": list(px), "at": at,
        "C": {q: dict(P(answers, q)) for q in FACT_CHOICES
              if q in answers and answers[q].get("type") == "choice"},
    }


def gave_up(fields: dict[str, Any] | None) -> bool:
    j = (fields or {}).get(JEV_KEY)
    if not isinstance(j, dict) or j.get("review") != HELD:
        return False
    return j.get("status") == GAVE_UP or (j.get("status") == "ok" and j.get("frames") == [] and "retries" in j)


GAVE_UP_MARK = "gave_up"
REJECT_MARK = "image_rejected"
TERMINAL_MARKERS = (HELD, GAVE_UP_MARK, REJECTED, REJECT_MARK, REJECT_TEXT[0])
STOP_DETAILS = {
    REJECTED: "TypeSafe rejected the full image or every full video frame: skipped by sweeps",
    GAVE_UP: "Jev gave up after source failures: skipped by sweeps (re-read from the item to retry)",
}


def stop_reason(fields: dict[str, Any] | None) -> str | None:
    if rejected(fields):
        return REJECTED
    j = (fields or {}).get(JEV_KEY)
    if gave_up(fields) or (isinstance(j, dict) and j.get(GAVE_UP_MARK) is True):
        return GAVE_UP
    return None


def retries_spent(fields: dict[str, Any] | None) -> bool:
    return stop_reason(fields) is not None


def invalid_image_error(text: str) -> bool:
    return all(token in text for token in REJECT_TEXT)


def rejected(fields: dict[str, Any] | None) -> bool:
    j = (fields or {}).get(JEV_KEY)
    if not isinstance(j, dict):
        return False
    return (j.get(REJECT_MARK) is True or j.get("status") == REJECTED
            or (j.get("status") == "error" and invalid_image_error(str(j.get("error") or ""))))


def keep_reject(prev_fields: dict[str, Any], blob_obj: dict[str, Any]) -> dict[str, Any]:
    if blob_obj.get("status") == REJECTED or rejected(prev_fields):
        return {**blob_obj, REJECT_MARK: True}
    return blob_obj


def current(fields: dict[str, Any] | None) -> bool:
    j = (fields or {}).get(JEV_KEY)
    return (isinstance(j, dict) and j.get("v") == VERSION and j.get("status") == "ok" and "lane5" in j
            and isinstance(j.get("state"), dict)
            and (j.get("kind") != "video" or (j.get("vv") == VIDEO_VERSION and isinstance(j.get("frames"), list)))
            and not gave_up(fields))


def json_or_empty(col: Any) -> Any:
    ai = func.coalesce(col, "")
    return case((func.json_valid(ai), ai), else_=literal("{}"))


def current_sql(col: Any) -> Any:
    ai = func.coalesce(col, "")
    ok = json_or_empty(col)
    j = lambda path: func.json_extract(ok, f"$.{JEV_KEY}.{path}")  # noqa: E731
    kind = lambda path: func.json_type(ok, f"$.{JEV_KEY}{path}")  # noqa: E731
    video = func.coalesce(j("kind"), "") == "video"
    legacy_gave_up = ((func.coalesce(j("review"), "") == HELD) & kind(".retries").isnot(None)
                      & (kind(".frames") == "array") & (func.json_array_length(ok, f"$.{JEV_KEY}.frames") == 0))
    return ((func.instr(ai, f'"{JEV_KEY}"') > 0) & (kind("") == "object") & (j("v") == VERSION)
            & (j("status") == "ok") & kind(".lane5").isnot(None) & (kind(".state") == "object")
            & (~video | ((j("vv") == VIDEO_VERSION) & (kind(".frames") == "array"))) & ~legacy_gave_up)


MANUAL = "manual"


def ai_read(fields: dict[str, Any] | None) -> bool:
    return current(fields) and (fields or {})[JEV_KEY].get("made") != MANUAL


TOP_K = 3
RANK = {"free": 0, "$10": 1, "$50": 2, "$100": 3}


def max_rec(recs):
    out = {}
    for q in recs[0]:
        xs = [r[q] for r in recs if q in r]
        if xs[0]["type"] == "noul": out[q] = {**xs[0], "noul": max(x["noul"] for x in xs)}
        else:
            pr = {o: max(x["probabilities"].get(o, 0) for x in xs) for o in xs[0]["probabilities"]}; out[q] = {**xs[0], "probabilities": pr, "choice": max(pr, key=pr.get)}
    return out


def sev(d): return max(d.get("penetration_p", 0), d.get("crotch_pb", 0), d.get("crotch_n", 0), d.get("breasts_pb", 0), d.get("breasts_n", 0))


def video_targets(recs: list[dict[str, Any]], need: str, k: int = TOP_K) -> list[int]:
    if not recs:
        return []
    D = [derive8(r) for r in recs]
    comb = derive8({"resp": {"answers": max_rec([r["resp"]["answers"] for r in recs])}})
    pool = [i for i in range(len(recs)) if D[i][need]] or (list(range(len(recs))) if comb.get(need) else [])
    return sorted(pool, key=lambda i: -sev(D[i]))[:k]


def video_final(recs: list[dict[str, Any]], scores: list[dict[str, float] | None]) -> tuple[list[dict[str, Any]], int]:
    ds = [final(r, s) for r, s in zip(recs, scores)]
    return ds, max(range(len(ds)), key=lambda i: (RANK[ds[i]["lane5"]], sev(ds[i]), -i))


Order = "list[tuple[str, list[str] | None]]"


def pack(answers: dict[str, Any], order: Order) -> list[Any]:
    out: list[Any] = []
    for q, opts in order:
        x = answers[q]
        if opts is None:
            out.append(round(float(x["noul"]), 4))
        else:
            pr = x["probabilities"]
            out.append([opts.index(x["choice"]), *(round(float(pr.get(o, 0)), 4) for o in opts)])
    return out


def unpack(vals: list[Any], order: Order) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for (q, opts), v in zip(order, vals):
        if opts is None:
            out[q] = {"type": "noul", "noul": v}
        else:
            out[q] = {"type": "choice", "choice": opts[v[0]], "probabilities": dict(zip(opts, v[1:]))}
    return out


def order_of(qs: dict[str, dict]) -> Order:
    return [(k, None if q["type"] == "noul" else list(q["criteria"])) for k, q in qs.items()]


ORDER: dict[str, Order] = {
  "1": [
    ('person_present', None), ('people_count', ['one', 'two_or_more', 'none']), ('nipple_visible_a', None),
    ('nipple_visible_b', None), ('nipple_through_fabric', None), ('vulva_visible_a', None),
    ('vulva_visible_b', None), ('butt_cheeks_bare', None), ('penetration', None), ('penetration_b', None),
    ('breasts_state_a', ['bare', 'sheer_covered', 'sexy_covered', 'normal_covered', 'hidden_not_worn', 'not_visible']),
    ('breasts_state_b', ['not_visible', 'hidden_not_worn', 'normal_covered', 'sexy_covered', 'sheer_covered', 'bare']),
    ('crotch_state_a', ['bare', 'sheer_covered', 'sexy_covered', 'normal_covered', 'hidden_not_worn', 'not_visible']),
    ('crotch_state_b', ['not_visible', 'hidden_not_worn', 'normal_covered', 'sexy_covered', 'sheer_covered', 'bare']),
    ('butt_state_a', ['bare', 'sheer_covered', 'sexy_covered', 'normal_covered', 'hidden_not_worn', 'not_visible']),
    ('added_text', ['caption_text', 'emoji_or_sticker_only', 'nothing_added']), ('watermark', None),
    ('clothing_print_text', None), ('censor_edit', None),
    ('toy', ['no_toy', 'toy_visible_not_in_use', 'toy_touching_or_inserted']),
    ('feet_detail_a', ['not_in_picture', 'bare', 'socks', 'stockings_fishnets_nylons', 'heels', 'other_shoes']),
    ('feet_detail_b', ['other_shoes', 'heels', 'stockings_fishnets_nylons', 'socks', 'bare', 'not_in_picture']),
    ('feet_focus', None),
    ('outfit', ['nude', 'topless_with_bottoms', 'lingerie_or_bodysuit', 'swimwear', 'everyday_clothes', 'sheet_or_towel']),
    ('setting', ['bedroom', 'bathroom', 'living_room', 'kitchen', 'outdoors', 'car', 'gym', 'other']),
    ('mirror_selfie', None), ('hair', ['down', 'ponytail_or_bun', 'braids', 'covered_or_not_visible']),
    ('self_touch', None), ('legs_spread', None), ('mouth_tease', None), ('topless', None), ('see_through', None),
    ('pulling_clothes', None), ('tongue_out', None), ('smiling', None), ('jewelry', None), ('phone_visible', None),
    ('pose', ['standing', 'sitting', 'kneeling', 'lying_on_back', 'lying_on_stomach', 'lying_on_side', 'all_fours_or_bent_over', 'close_up_no_pose']),
    ('framing', ['face_close_up', 'face_and_chest', 'upper_body', 'most_of_body', 'full_body', 'body_part_close_up', 'body_no_face']),
    ('face_visible', ['full_face', 'partial_face', 'no_face']), ('facing', ['toward_camera', 'side', 'away']),
    ('looking_at_camera', None), ('breasts_focus', None), ('butt_focus', None), ('crotch_focus', None),
    ('wears_heels', None), ('wears_stockings_or_fishnets', None), ('wears_socks', None), ('bare_toes_visible', None),
    ('soles_visible', None), ('feet_in_water', None), ('multi_panel', None),
  ],
  "2": [
    ('nipple_visible_a', None), ('nipple_visible_b', None), ('vulva_visible_a', None), ('vulva_visible_b', None),
    ('breasts_state_a', ['bare', 'sheer_covered', 'sexy_covered', 'normal_covered', 'hidden_not_worn', 'not_visible']),
    ('breasts_state_b', ['not_visible', 'hidden_not_worn', 'normal_covered', 'sexy_covered', 'sheer_covered', 'bare']),
    ('crotch_state_a', ['bare', 'sheer_covered', 'sexy_covered', 'normal_covered', 'hidden_not_worn', 'not_visible']),
    ('crotch_state_b', ['not_visible', 'hidden_not_worn', 'normal_covered', 'sexy_covered', 'sheer_covered', 'bare']),
    ('penetration', None), ('penetration_b', None), ('topless', None), ('nipple_through_fabric', None),
  ],
  "L": [
    ('vulva_visible_a', None), ('vulva_visible_b', None),
  ],
}
RESP = {"1": "resp", "2": "resp2", "L": "respL"}
NN = ("FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED")


def frame_recs(jev: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, float] | None]]:
    recs = [{RESP[p]: {"answers": unpack(f[p], ORDER[p])} for p in ORDER if p in f} for f in jev["frames"]]
    nn_list = [dict(zip(NN, f["nn"])) if isinstance(f.get("nn"), list) else None for f in jev["frames"]]
    return recs, nn_list


BODY = ("breasts_bare", "crotch_bare", "penetration")
BODY_WORST = "worst"
REGION_BODY = {"breasts": "breasts_bare", "crotch": "crotch_bare", "penetration": "penetration"}
_PICKED = {v: k for k, v in REGION_BODY.items()}


def worst(vals: Any) -> str:
    vals = list(vals)
    return "y" if "y" in vals else "n" if vals and all(v == "n" for v in vals) else "unsure"


def worst_body(ds: list[dict[str, Any]]) -> dict[str, str]:
    return {k: worst(d.get(k) for d in ds) for k in BODY}


UNDECODED = "undecoded"


def body(jev: dict[str, Any]) -> dict[str, Any]:
    own = {k: jev.get(k) for k in BODY}
    op = set(jev.get("op") or ())
    if (jev.get("kind") != "video" or jev.get("body") == BODY_WORST or read_lane(jev) != "free"
            or "lane" in op or not jev.get("frames")):
        return own
    try:
        derived = worst_body(video_final(*frame_recs(jev))[0])
    except Exception:  # noqa: BLE001
        return {k: own[k] if _PICKED[k] in op else UNDECODED for k in BODY}
    return {k: own[k] if _PICKED[k] in op else worst((own[k], derived[k])) for k in BODY}


def undecoded(jev: Any) -> bool:
    return current({JEV_KEY: jev}) and UNDECODED in body(jev).values()


def bare_regions(jev: Any, b: dict[str, Any] | None = None) -> dict[str, bool] | None:
    lane = read_lane(jev) if isinstance(jev, dict) else None
    if not current({JEV_KEY: jev}) or lane not in (*PAID, "free"):
        return None
    firm = "lane" not in (jev.get("op") or ())
    b = b if b is not None else body(jev)
    bare_b = lane == "$10" or (b["breasts_bare"] == "y" and (firm or lane in ("$50", "$100")))
    bare_v = lane == "$50" or (lane == "$100" and jev.get("crotch_bare") != "n") \
        or (firm and b["crotch_bare"] == "y")
    return {"breasts_vis": bare_b, "vulva_vis": bare_v, "anus_vis": lane == "$100" and not bare_v}


def body_free(jev: dict[str, Any]) -> bool:
    return all(v == "n" for v in body(jev).values())


def video_blob(ds: list[dict[str, Any]], top: int, recs: list[dict[str, Any]],
               scores: list[dict[str, float] | None], *,
               frames: list[dict[str, Any]], passes: list[str], tok: int, px: list[list[int]], at: str, src: str,
               review: str | None, nbytes: int) -> dict[str, Any]:
    b = blob(ds[top], scores[top], passes=passes, tok=tok, px=px[top], at=at, answers=overlay(recs[top], ds[top]))
    b.update(kind="video", vv=VIDEO_VERSION, frame=top, frames=frames, src=src, review=review or None,
             bytes=int(nbytes), body=BODY_WORST)
    if b["lane5"] == "free":
        b.update(worst_body(ds))
    if review and b["lane5"] != "$100":
        b.update(lane5="review", read_lane5=b["lane5"])
    return b


def read_lane(jev: Any) -> Any:
    lane = (jev or {}).get("lane5")
    return (jev or {}).get("read_lane5") if lane == "review" else lane
