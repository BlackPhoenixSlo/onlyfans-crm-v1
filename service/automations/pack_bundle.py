"""service/automations/pack_bundle.py — shoot-coherent PPV bundle composition."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from sqlalchemy import or_, select

from db.engine import get_session
from db.models import VaultItem, VaultSend
from . import content_contract, content_resolver, vault_meaning
from .pack_pricing import MOVING_KINDS, TIER_RANK

SELL_BUNDLES = ("shoot", "fill")
DEFAULT_BUNDLE_MIN_PHOTOS = 3
DEFAULT_BUNDLE_MAX_PHOTOS = 5
BUNDLE_MIN_PHOTOS_RANGE = (2, 5)
BUNDLE_MAX_PHOTOS_RANGE = (2, 10)

_SUBJECT_SIM_FLOOR = 0.50
_GENERIC_SIM_FLOOR = 0.25


@dataclass(frozen=True)
class ItemMeta:
    media_id: int
    kind: str
    tier: str
    content_hash: str
    script_id: str
    described: bool

    @property
    def tier_rank(self) -> int:
        return TIER_RANK.get(self.tier, 1)


async def _load_meta(account_id: str, media_ids: Iterable[int]) -> dict[int, ItemMeta]:
    ids = sorted({int(m) for m in media_ids})
    if not ids:
        return {}
    async with get_session() as s:
        rows = (await s.execute(
            select(
                VaultItem.media_id, VaultItem.kind, VaultItem.explicitness_tier,
                VaultItem.content_hash, VaultItem.script_id, VaultItem.describe_status,
            ).where(
                VaultItem.account_id == str(account_id),
                VaultItem.media_id.in_(ids),
                VaultItem.removed_at.is_(None),
                or_(VaultItem.describe_status.is_(None),
                    VaultItem.describe_status != "blocked_drm"),
            )
        )).all()
    return {
        int(m): ItemMeta(
            media_id=int(m),
            kind=str(k or "photo").strip().lower(),
            tier=str(t or "suggestive").strip().lower(),
            content_hash=str(h or "").strip(),
            script_id=str(sid or "").strip(),
            described=(str(st or "").strip().lower() == "described"),
        )
        for m, k, t, h, sid, st in rows
    }


async def _fan_sent_and_hashes(
    account_id: str,
    fan_id: int,
    bought: set[int],
) -> tuple[set[int], set[str], set[str]]:
    """Return `(sent_ids, bought_hashes, sent_hashes)` for this fan."""
    async with get_session() as s:
        sent_rows = (await s.execute(
            select(VaultSend.media_id).where(
                VaultSend.account_id == str(account_id),
                VaultSend.fan_id == int(fan_id),
            )
        )).scalars().all()
        sent_ids = {int(m) for m in sent_rows}
        all_ids = sorted(bought | sent_ids)
        if not all_ids:
            return sent_ids, set(), set()
        hrows = (await s.execute(
            select(VaultItem.media_id, VaultItem.content_hash).where(
                VaultItem.account_id == str(account_id),
                VaultItem.media_id.in_(all_ids),
            )
        )).all()
    bought_hashes: set[str] = set()
    sent_hashes: set[str] = set()
    for mid, h in hrows:
        hv = str(h or "").strip()
        if not hv:
            continue
        if int(mid) in bought:
            bought_hashes.add(hv)
        sent_hashes.add(hv)
    return sent_ids, bought_hashes, sent_hashes


def _dedupe_ids(
    ids: list[int],
    meta: dict[int, ItemMeta],
    blocked_hashes: set[str],
) -> list[int]:
    out: list[int] = []
    seen_h: set[str] = set(blocked_hashes)
    for mid in ids:
        info = meta.get(mid)
        if info is None or (info.content_hash and info.content_hash in seen_h):
            continue
        if info.content_hash:
            seen_h.add(info.content_hash)
        out.append(mid)
    return out


async def _sql_tier_fill(
    account_id: str,
    *,
    kind: str,
    max_rank: int,
    same_rank: bool,
    exclude: set[int],
    limit: int,
) -> list[int]:
    allowed_tiers = [
        t for t, r in TIER_RANK.items()
        if (r == max_rank if same_rank else r <= max_rank)
    ]
    async with get_session() as s:
        q = select(VaultItem.media_id).where(
            VaultItem.account_id == str(account_id),
            VaultItem.removed_at.is_(None),
            VaultItem.kind == kind,
            VaultItem.describe_status == "described",
        )
        if allowed_tiers:
            q = q.where(VaultItem.explicitness_tier.in_(allowed_tiers))
        rows = (await s.execute(
            q.order_by(VaultItem.created_at.desc()).limit(max(limit * 4, 40))
        )).scalars().all()
    return [int(m) for m in rows if int(m) not in exclude][:limit * 2]


@dataclass(frozen=True)
class _BundleCtx:
    account_id: str
    anchor: ItemMeta
    deduped: list[int]
    meta: dict[int, ItemMeta]
    contract: content_resolver.Contract
    cfg: dict
    bundle_mode: str
    req_count: int | None
    generic: bool
    base_min_items: int
    is_substitute: bool
    bought: set[int]
    fill_exclude: set[int]
    seen_hashes: set[str]

    def tier_ok(self, mid: int) -> bool:
        info = self.meta.get(mid)
        if info is None:
            return False
        if self.generic:
            return info.tier_rank == self.anchor.tier_rank
        return info.tier_rank <= self.anchor.tier_rank

    def pool_tier_order(self, candidates: list[int]) -> list[int]:
        preferred = [m for m in candidates if self.tier_ok(m)]
        if self.generic:
            return preferred
        # Specific subject asks may include other resolver-verified non-hardcore
        # items from `deduped` so a $0 fan isn't starved across suggestive/explicit.
        fallback = [
            m for m in candidates
            if not self.tier_ok(m) and self.meta[m].tier_rank <= TIER_RANK["explicit"]
        ]
        return preferred + fallback

    def eff_min(self, *, fill_min_photos: int | None = None) -> int:
        if self.is_substitute:
            return 1
        if self.req_count is not None:
            return min(self.base_min_items, self.req_count)
        if fill_min_photos is not None:
            return fill_min_photos
        return self.base_min_items

    def append_unique(
        self,
        target: list[int],
        candidates: list[int],
        meta_map: dict[int, ItemMeta],
        cap: int,
        *,
        hashes: set[str] | None = None,
    ) -> None:
        used_hashes = self.seen_hashes if hashes is None else hashes
        have = set(target)
        for mid in candidates:
            if len(target) >= cap:
                break
            if mid in have:
                continue
            info = meta_map.get(mid)
            if info is None:
                continue
            if info.content_hash and info.content_hash in used_hashes:
                continue
            if info.content_hash:
                used_hashes.add(info.content_hash)
            target.append(mid)
            have.add(mid)

    async def _subject_ok(self, kind: str, exclude: set[int], limit: int) -> set[int]:
        subj = " ".join(str(self.contract.subject or "").split()).strip()
        if not subj or not self.cfg.get("vault_meaning_enabled"):
            return set()
        floor = float(self.cfg.get("vault_meaning_min_score", vault_meaning.DEFAULT_MIN_SCORE))
        hits = await vault_meaning.rank(
            self.account_id, subj, media_kind=kind, exclude=exclude,
            company=self.contract.company, limit=max(limit, 30), min_score=floor,
            provider=self.cfg.get("vault_meaning_provider"),
            model=self.cfg.get("vault_meaning_model"),
        )
        return {h.media_id for h in hits}

    async def vault_fill(
        self,
        kind: str,
        chosen: list[int],
        cap: int,
        *,
        include_shoot: bool = False,
    ) -> None:
        if self.bundle_mode != "fill" or len(chosen) >= cap or self.contract.strict:
            return
        # When the fan stated explicit exclusions (e.g. "no socks"), never pad
        # outside resolver-verified `deduped` candidates on a subject ask.
        if not self.generic and self.contract.exclusions:
            return
        excl = self.fill_exclude | set(chosen)
        extra_shoot = (
            await vault_meaning.shoot_mates_async(
                self.account_id, self.anchor.media_id, allowed_ids=None,
                exclude=excl, exclude_hashes=self.seen_hashes,
                media_kind=kind, same_tier_only=self.generic,
                company=self.contract.company, limit=cap * 2,
            )
            if include_shoot else []
        )
        sim_floor = _GENERIC_SIM_FLOOR if self.generic else _SUBJECT_SIM_FLOOR
        sim_extra = await vault_meaning.similar_pieces_async(
            self.account_id, self.anchor.media_id, allowed_ids=None,
            exclude=excl | set(extra_shoot), exclude_hashes=self.seen_hashes,
            media_kind=kind, same_tier_only=self.generic,
            company=self.contract.company, min_score=sim_floor, limit=cap * 3,
        )
        fill_raw = extra_shoot + sim_extra
        # Subject-specific asks must NEVER attach whole-vault fillers (even same-shoot)
        # that do not match the requested subject, and never use blind SQL recency fill.
        if not self.generic and fill_raw:
            subj_ok = await self._subject_ok(kind, excl, cap * 4)
            fill_raw = [m for m in fill_raw if m in subj_ok]
        if self.generic and not fill_raw:
            fill_raw = await _sql_tier_fill(
                self.account_id, kind=kind, max_rank=self.anchor.tier_rank,
                same_rank=True, exclude=excl, limit=cap * 2,
            )
        if not fill_raw:
            return
        fill_meta = await _load_meta(self.account_id, fill_raw)
        kept: list[int] = []
        for mid in fill_raw:
            info = fill_meta.get(mid)
            if info is None or not info.described:
                continue
            if kind == "video":
                if info.kind not in MOVING_KINDS:
                    continue
            elif info.kind != kind:
                continue
            if self.generic and info.tier_rank != self.anchor.tier_rank:
                continue
            if not self.generic and info.tier_rank > self.anchor.tier_rank:
                continue
            kept.append(mid)
        if kept and not self.contract.company:
            solo = set(await content_resolver.solo_only(self.account_id, kept))
            kept = [m for m in kept if m in solo]
        self.append_unique(chosen, kept, fill_meta, cap)


async def _compose_videos(ctx: _BundleCtx) -> tuple[list[int], int | None, int]:
    if ctx.req_count is None:
        return ctx.deduped, None, ctx.base_min_items
    chosen = [ctx.anchor.media_id]
    vids = [m for m in ctx.deduped[1:] if m in ctx.meta and ctx.meta[m].kind in MOVING_KINDS]
    ctx.append_unique(chosen, ctx.pool_tier_order(vids), ctx.meta, ctx.req_count)
    await ctx.vault_fill("video", chosen, ctx.req_count)
    return chosen, len(chosen), ctx.eff_min()


async def _compose_photos(ctx: _BundleCtx) -> tuple[list[int], int | None, int]:
    if ctx.bundle_mode != "fill":
        assert ctx.req_count is not None
        chosen = [ctx.anchor.media_id]
        rest = [m for m in ctx.deduped[1:] if m in ctx.meta and ctx.meta[m].kind == "photo" and ctx.tier_ok(m)]
        ctx.append_unique(chosen, rest, ctx.meta, ctx.req_count)
        return chosen, len(chosen), ctx.eff_min()

    lo_min, hi_min = BUNDLE_MIN_PHOTOS_RANGE
    lo_max, hi_max = BUNDLE_MAX_PHOTOS_RANGE
    min_p = max(lo_min, min(hi_min, int(ctx.cfg.get("sell_bundle_min_photos") or DEFAULT_BUNDLE_MIN_PHOTOS)))
    max_p = max(min_p, min(hi_max, int(ctx.cfg.get("sell_bundle_max_photos") or DEFAULT_BUNDLE_MAX_PHOTOS)))
    target_n = min(max_p, ctx.req_count) if ctx.req_count is not None else min_p
    shoot_cap = target_n if ctx.req_count is not None else max_p
    chosen = [ctx.anchor.media_id]

    mates = await vault_meaning.shoot_mates_async(
        ctx.account_id, ctx.anchor.media_id, allowed_ids=ctx.deduped,
        exclude=ctx.bought, exclude_hashes=ctx.seen_hashes,
        media_kind="photo", same_tier_only=ctx.generic,
        company=ctx.contract.company, limit=max(0, shoot_cap - 1),
    )
    # Revalidate indexed mates against live DB meta so stale index tiers cannot
    # admit a newly upgraded hardcore item into a suggestive bundle.
    mates = [m for m in mates if m in ctx.meta and ctx.meta[m].kind == "photo" and ctx.tier_ok(m)]
    if not mates and ctx.anchor.script_id:
        mates = [
            m for m in ctx.deduped[1:]
            if m in ctx.meta and ctx.meta[m].kind == "photo"
            and ctx.meta[m].script_id == ctx.anchor.script_id
            and ctx.tier_ok(m)
        ]
    ctx.append_unique(chosen, mates, ctx.meta, shoot_cap)

    if len(chosen) < target_n:
        pool_photos = [
            m for m in ctx.deduped[1:]
            if m not in chosen and m in ctx.meta and ctx.meta[m].kind == "photo"
        ]
        rest = ctx.pool_tier_order(pool_photos)
        if rest:
            rest_set = set(rest)
            sim_order = await vault_meaning.similar_pieces_async(
                ctx.account_id, ctx.anchor.media_id, allowed_ids=rest,
                exclude=ctx.bought | set(chosen), exclude_hashes=ctx.seen_hashes,
                media_kind="photo", same_tier_only=ctx.generic,
                company=ctx.contract.company, limit=len(rest),
            )
            sim_order = [m for m in sim_order if m in rest_set]
            ordered = sim_order + [m for m in rest if m not in set(sim_order)]
            ctx.append_unique(chosen, ordered, ctx.meta, target_n)

    await ctx.vault_fill("photo", chosen, target_n, include_shoot=True)
    return chosen, len(chosen), ctx.eff_min(fill_min_photos=min_p)


async def compose_bundle(
    account_id: str,
    fan_id: int,
    contract: content_resolver.Contract,
    avail_ids: list[int],
    bought: set[int],
    cfg: dict,
    *,
    base_min_items: int,
    is_substitute: bool = False,
    rejected_ids: Iterable[int] = (),
) -> tuple[list[int], int | None, int]:
    """Compose a shoot-coherent PPV bundle when `sell_bundle="fill"` or `sell_count` is on."""
    bundle_mode = str(cfg.get("sell_bundle") or "shoot").strip().lower()
    use_count = bool(cfg.get("sell_count", False))
    req_count = content_contract.asked_count(contract.quote) if use_count else None
    if (bundle_mode != "fill" and req_count is None) or not avail_ids:
        return avail_ids, None, base_min_items

    sent_ids, bought_hashes, sent_hashes = await _fan_sent_and_hashes(account_id, fan_id, bought)
    meta = await _load_meta(account_id, avail_ids)
    deduped = _dedupe_ids(avail_ids, meta, bought_hashes)
    if not deduped:
        return [], None, base_min_items

    anchor = meta[deduped[0]]
    seen_hashes = set(sent_hashes)
    if anchor.content_hash:
        seen_hashes.add(anchor.content_hash)
    ctx = _BundleCtx(
        account_id=account_id,
        anchor=anchor,
        deduped=deduped,
        meta=meta,
        contract=contract,
        cfg=cfg,
        bundle_mode=bundle_mode,
        req_count=req_count,
        generic=is_substitute or (contract.is_ask and not (contract.subject or contract.category)),
        base_min_items=base_min_items,
        is_substitute=is_substitute,
        bought=bought,
        fill_exclude=bought | sent_ids | {int(m) for m in rejected_ids},
        seen_hashes=seen_hashes,
    )

    if anchor.kind in MOVING_KINDS:
        return await _compose_videos(ctx)
    if anchor.kind == "photo":
        return await _compose_photos(ctx)

    if req_count is None:
        return deduped, None, base_min_items
    same_kind = [m for m in deduped if m in meta and meta[m].kind == anchor.kind]
    return same_kind[:req_count], min(req_count, len(same_kind)), ctx.eff_min()
