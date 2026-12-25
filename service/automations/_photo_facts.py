"""service/automations/_photo_facts.py — the canon slots a fan can check against
her photos (`PERSONA_FACTS_FROM_PHOTOS`: looks, tattoos, pets).

No vision call: the vault describer already wrote a sentence per photo and video,
so this reads those. One text call groups the sentences, and CODE decides what
counts — a feature needs `MIN_SIGHTINGS` separate media behind it, because the
describer sees one still at a time and misreads some (one item in 1,594 gave a
creator a face tattoo she does not have).

Proposes only. An empty slot means "not seen enough", never "she has none".

Also reports where the persona and the photos DISAGREE. Found live: a persona named
two dog breeds and the chat told fans so, while the "with my dogs" photo it sends
shows a different breed.
"""
from __future__ import annotations

import json
import re

from sqlalchemy import func, or_, select

import llm_client                   # call .chat at runtime so tests can patch it
from db.engine import get_session
from db.models import VaultItem
from jsonsafe import load_dict

from ._voice import pronouns

MIN_SIGHTINGS = 3
_PER_FEATURE = 40           # newest sentences per feature; hair alone has hundreds
_CLIP = 240

# feature → (slot, the words that make a sentence evidence for it)
_FEATURES: dict[str, tuple[str, re.Pattern[str]]] = {
    "hair": ("looks", re.compile(
        r"\b(blonde?|brunette|redhead|(brown|black|dark|red|pink|grey|gray|auburn|"
        r"curly|wavy)[\w\s,-]{0,20}hair)\b", re.I)),
    "eyes": ("looks", re.compile(r"\b(blue|green|brown|hazel|gr[ae]y)[- ]eye(s|d)\b", re.I)),
    "piercing": ("looks", re.compile(r"\bpierc(ing|ings|ed)\b", re.I)),
    "marks": ("looks", re.compile(r"\b(freckle[sd]?|birthmark|dimples?|beard|mustache)\b", re.I)),
    "tattoo": ("tattoos", re.compile(r"\btattoo(s|ed)?\b", re.I)),
    "pet": ("pets", re.compile(
        r"(?<!hot )\b(dogs?|pupp(y|ies)|retriever|cats?|kittens?|horses?)\b"
        r"(?![- ](ears?|eared|shaped|style|costume|print))", re.I)),
}
_SQL_WORDS = ("blond", "brunette", "redhead", "hair", "eye", "pierc", "freckle",
              "birthmark", "dimple", "beard", "mustache", "tattoo",
              " dog", "pupp", "retriever", " cat", "kitten", " horse")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


async def _evidence(account_id: str) -> dict[str, dict[int, str]]:
    """slot → {media_id: the sentences that mention the feature}, solo media only —
    with a partner in frame the tattoo may be the partner's."""
    text = func.coalesce(VaultItem.description, "") + " " + func.coalesce(
        VaultItem.video_description, "")
    async with get_session() as s:
        rows = (await s.execute(
            select(VaultItem.media_id, text)
            .where(VaultItem.account_id == account_id,
                   VaultItem.removed_at.is_(None),
                   func.json_extract(VaultItem.ai_fields_json, "$.people_count") == 1,
                   or_(*(text.ilike(f"%{w}%") for w in _SQL_WORDS)))
            .order_by(VaultItem.media_id.desc())
        )).all()
    out: dict[str, dict[int, str]] = {}
    taken = dict.fromkeys(_FEATURES, 0)
    for media_id, body in rows:
        for sentence in _SENTENCE_RE.split(body.strip()):
            for name, (slot, rx) in _FEATURES.items():
                if taken[name] >= _PER_FEATURE or not rx.search(sentence):
                    continue
                seen = out.setdefault(slot, {})
                if sentence not in seen.get(media_id, ""):
                    seen[media_id] = f"{seen.get(media_id, '')} {sentence}".strip()[:_CLIP]
                    taken[name] += 1
    return out


def _system(voice: object) -> str:
    p = pronouns(voice)
    return (
        "You are given sentences describing photos of ONE adult creator, newest "
        f"first, each with its photo id, and {p.possessive} written profile. List the "
        f"lasting features of {p.possessive} body, and {p.possessive} pets, that the "
        "sentences state. Respond with a SINGLE JSON object:\n"
        '{"looks": [{"fact": "", "ids": []}], "tattoos": [{"fact": "", "ids": []}], '
        '"pets": [{"fact": "", "ids": []}], '
        '"conflicts": [{"profile": "", "photos": "", "ids": []}]}\n'
        "RULES:\n"
        "- `looks`: hair colour and length, eye colour, piercings, facial hair, "
        "freckles. `tattoos`: one entry per tattoo, with where it is. `pets`: one "
        "entry per kind of animal, with its breed or colour.\n"
        "- `conflicts`: only where the profile states something about looks, tattoos "
        "or pets that the photos contradict. `profile` is what it says, `photos` what "
        "they show, a few words each. A thing the photos merely do not show is NOT a "
        "conflict.\n"
        "- Take facts from the sentences only, never from the profile.\n"
        "- `ids`: EVERY photo id whose sentence states that feature. Never cite an "
        "id that does not.\n"
        "- One entry per feature. Merge different wordings of the same one; for the "
        "side of the body use the side most photos give (mirror selfies flip it).\n"
        "- If hair changed over time, give only the newest.\n"
        "- `fact` is 2 to 6 plain words, no pronouns: \"long brown hair\", \"small "
        "tattoo on left hip\". Never add a design, meaning or colour nobody states.\n"
        "- Skip clothes, makeup, nails, jewellery that is not a piercing, body "
        "size, age and ethnicity. Skip a tattoo on a hand that is touching "
        f"{p.possessive} body: it can be someone else's.\n"
        "- Never say a feature is absent. Nothing stated means an empty list."
    )


def _backed(row: object, seen: set[int]) -> set[int]:
    """The ids in one model row that we really sent, or none if too few."""
    ids = row.get("ids") if isinstance(row, dict) else None
    real = {int(i) for i in ids if str(i).isdigit()} & seen if isinstance(ids, list) else set()
    return real if len(real) >= MIN_SIGHTINGS else set()


async def read(account_id: str, *, profile: dict, voice: object, model: str) -> dict:
    """{"facts": {slot: {"value", "photos"}}, "conflicts": ["…"]} — only what enough
    photos settle. `profile` is the persona text and facts to check them against."""
    evidence = {k: v for k, v in (await _evidence(account_id)).items()
                if len(v) >= MIN_SIGHTINGS}
    if not evidence:
        return {"facts": {}, "conflicts": []}
    res = await llm_client.chat(
        model=model,
        messages=[{"role": "system", "content": _system(voice)},
                  {"role": "user", "content": json.dumps(
                      {"profile": profile,
                       "photos": {slot: [{"id": i, "text": t} for i, t in seen.items()]
                                  for slot, seen in evidence.items()}},
                      ensure_ascii=False)}],
        purpose="enrich_persona",
        account_id=account_id,
        response_format={"type": "json_object"},
        temperature=0,
    )
    raw = load_dict(res.content)

    def rows(key: str) -> list:
        return raw[key] if isinstance(raw.get(key), list) else []

    facts: dict[str, dict] = {}
    for slot, seen in evidence.items():
        kept: list[str] = []
        photos: set[int] = set()
        for row in rows(slot):
            ids = _backed(row, set(seen))
            fact = str(row.get("fact") or "").strip(" .") if ids else ""
            if fact and len(", ".join([*kept, fact])) <= _CLIP:
                kept.append(fact)
                photos |= ids
        if kept:
            facts[slot] = {"value": ", ".join(kept), "photos": len(photos)}
    every_id = {i for seen in evidence.values() for i in seen}
    conflicts = [
        f"persona says {str(row.get('profile'))[:80]}, photos show {str(row.get('photos'))[:80]}"
        for row in rows("conflicts")
        if _backed(row, every_id) and row.get("profile") and row.get("photos")]
    return {"facts": facts, "conflicts": conflicts}
