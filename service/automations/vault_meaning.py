from __future__ import annotations

import array
import asyncio
import gzip
import hashlib
import json
import logging
import math
import operator
import os
import struct
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import httpx
from sqlalchemy import select

import llm_client
import llm_providers
import tenant_keys
import vault_scripts
from db.engine import get_session
from db.models import VaultFolder, VaultFolderItem, VaultItem
from jsonsafe import load_json

log = logging.getLogger("of-relay.automation.vault_meaning")

DEFAULT_PROVIDER = "deepinfra"
DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_MIN_SCORE = 0.30
SUPPORTED_PROVIDERS = ("deepinfra", "openrouter")

_BATCH_SIZE = 64
_BATCH_TIMEOUT_S = 30.0
_QUERY_TIMEOUT_S = 4.0
_MAX_TEXT_CHARS = 1200
_DESC_SNIPPET_CHARS = 240
_SHOOT_FOLDER_MIN = 2
_SHOOT_FOLDER_MAX = 50
_QUERY_CACHE_MAX = 256
_QUERY_CACHE_TTL_S = 600.0
_BG_REFRESH_COOLDOWN_S = 900.0
_INDEX_MAGIC = b"VMB1"

_BULK_FOLDER_PREFIXES = (
    "ai-stories", "ai-mass", "ai-safe explicit", "ai-clips",
    "ai-tease ", "ai-explicit ",
)


@dataclass(frozen=True)
class PieceMeta:
    media_id: int
    kind: str
    tier: str
    desc: str
    content_hash: str
    script_id: str
    script_seq: int
    solo: int                # 1 = confirmed solo, 0 = unknown, -1 = company
    shoot_folders: tuple[str, ...]
    text_hash: str


@dataclass(frozen=True)
class Match:
    media_id: int
    score: float
    kind: str
    tier: str
    desc: str
    content_hash: str
    script_id: str
    shoot_folders: tuple[str, ...]


@dataclass
class _Index:
    account_id: str
    provider: str
    model: str
    dim: int
    updated_at: str
    pieces: list[PieceMeta]
    vecs: list[array.array]
    by_id: dict[int, int]
    folder_sizes: dict[str, int]
    mtime_ns: int = 0


_index_cache: dict[str, _Index] = {}
_query_cache: OrderedDict[tuple[str, str, str], tuple[float, array.array]] = OrderedDict()
_refresh_locks: dict[str, asyncio.Lock] = {}
_bg_last_attempt: dict[str, float] = {}


def _store_dir() -> Path:
    explicit = os.environ.get("VAULT_MEANING_DIR", "").strip()
    if explicit:
        return Path(explicit)
    # Reuse the existing bind-mounted vault_stills parent on Docker deployments
    # so embeddings survive container rebuilds without compose edits.
    img_dir = os.environ.get("VAULT_IMAGE_DIR", "").strip()
    if img_dir:
        return Path(img_dir).parent / "meaning"
    return Path(__file__).resolve().parent.parent / "vault_meaning"


def _index_path(account_id: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(account_id))
    return _store_dir() / f"{safe}.vmb.gz"


def clear_cache(account_id: str | None = None) -> None:
    if account_id is None:
        _index_cache.clear()
        _query_cache.clear()
        _bg_last_attempt.clear()
    else:
        _index_cache.pop(str(account_id), None)
        _bg_last_attempt.pop(str(account_id), None)


def _normalize(vec: list[float] | array.array) -> array.array | None:
    arr = array.array("f", vec)
    norm = math.sqrt(sum(map(operator.mul, arr, arr)))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    inv = 1.0 / norm
    return array.array("f", (x * inv for x in arr))


def _piece_text(kind: str | None, description: str | None,
                video_description: str | None, search_text: str | None) -> str:
    k = str(kind or "").strip().lower()
    parts: list[str] = []
    seen_low: set[str] = set()
    for raw in (video_description, description, search_text):
        txt = " ".join(str(raw or "").split()).strip()
        low = txt.lower()
        if not txt or low == k or low in seen_low:
            continue
        seen_low.add(low)
        parts.append(txt)
    if not parts:
        return ""
    return " | ".join(parts)[:_MAX_TEXT_CHARS]


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _solo_flag(ai_fields_json: str | None) -> int:
    fields = load_json(ai_fields_json, {}) or {}
    if not isinstance(fields, dict):
        return 0
    if vault_scripts.is_solo(fields):
        return 1
    if vault_scripts.solo_known(fields):
        return -1
    return 0


def _is_bulk_folder_name(name: str | None) -> bool:
    low = str(name or "").strip().lower()
    return any(low.startswith(p) for p in _BULK_FOLDER_PREFIXES)


def _parse_of_folder_ids(raw: str | None) -> list[int]:
    if not raw:
        return []
    try:
        vals = json.loads(raw)
        if isinstance(vals, list):
            return [int(x) for x in vals if x is not None]
    except Exception:
        pass
    return []


async def _embedding_endpoint(account_id: str, provider: str) -> tuple[str, str]:
    prov_name = str(provider or DEFAULT_PROVIDER).strip().lower()
    if prov_name == "openrouter":
        owners = await tenant_keys.owners_of(str(account_id))
        key = ""
        if len(owners) == 1:
            key = await tenant_keys.get_key(owners[0], "openrouter")
        elif not owners:
            key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise llm_client.LLMConfigError("openrouter API key missing for vault_meaning")
        return "https://openrouter.ai/api/v1/embeddings", key

    prov = llm_providers.PROVIDERS.get(prov_name)
    if prov is None:
        raise llm_client.LLMConfigError(f"unknown embedding provider {prov_name!r}")
    key = await llm_client._tenant_api_key(str(account_id), prov, purpose="vault_meaning")
    return f"{prov.base_url.rstrip('/')}/embeddings", key


async def embed_texts(
    account_id: str,
    texts: list[str],
    *,
    provider: str = DEFAULT_PROVIDER,
    model: str = DEFAULT_MODEL,
    timeout_s: float = _BATCH_TIMEOUT_S,
) -> list[array.array | None]:
    if not texts:
        return []
    url, api_key = await _embedding_endpoint(account_id, provider)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    out: list[array.array | None] = [None] * len(texts)
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start:start + _BATCH_SIZE]
            resp = None
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    resp = await client.post(
                        url,
                        headers=headers,
                        json={"model": model, "input": batch},
                    )
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                        await asyncio.sleep(1.0 * (attempt + 1))
                        continue
                    break
                except (httpx.TimeoutException, httpx.TransportError) as e:
                    last_err = e
                    if attempt < 2:
                        await asyncio.sleep(1.0 * (attempt + 1))
                        continue
                    raise
            if resp is None:
                raise RuntimeError(f"embedding request failed: {last_err}")
            if resp.status_code >= 400:
                raise llm_client.LLMHTTPError(
                    f"embedding HTTP {resp.status_code}: {resp.text[:200]}",
                    status=resp.status_code,
                )
            data = resp.json().get("data") or []
            for item in data:
                idx = int(item.get("index", -1))
                emb = item.get("embedding")
                if 0 <= idx < len(batch) and isinstance(emb, list) and emb:
                    out[start + idx] = _normalize(emb)
    return out


def _save_index(idx: _Index) -> Path:
    path = _index_path(idx.account_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "account_id": idx.account_id,
        "provider": idx.provider,
        "model": idx.model,
        "dim": idx.dim,
        "updated_at": idx.updated_at,
        "folder_sizes": idx.folder_sizes,
        "pieces": [
            [
                p.media_id, p.kind, p.tier, p.desc, p.content_hash,
                p.script_id, p.script_seq, p.solo, list(p.shoot_folders), p.text_hash,
            ]
            for p in idx.pieces
        ],
    }
    meta_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".vmb-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as raw_f:
            with gzip.GzipFile(fileobj=raw_f, mode="wb", compresslevel=5) as gz:
                gz.write(_INDEX_MAGIC)
                gz.write(struct.pack("<I", len(meta_bytes)))
                gz.write(meta_bytes)
                for vec in idx.vecs:
                    gz.write(vec.tobytes())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    idx.mtime_ns = path.stat().st_mtime_ns
    _index_cache[str(idx.account_id)] = idx
    return path


def load_index(account_id: str) -> _Index | None:
    aid = str(account_id)
    path = _index_path(aid)
    if not path.is_file():
        _index_cache.pop(aid, None)
        return None
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return None
    cached = _index_cache.get(aid)
    if cached is not None and cached.mtime_ns == mtime_ns:
        return cached
    try:
        with gzip.open(path, "rb") as gz:
            magic = gz.read(4)
            if magic != _INDEX_MAGIC:
                return None
            hdr_len = struct.unpack("<I", gz.read(4))[0]
            header = json.loads(gz.read(hdr_len).decode("utf-8"))
            dim = int(header["dim"])
            raw_pieces = header.get("pieces") or []
            vec_bytes = gz.read()
        stride = dim * 4
        if dim <= 0 or len(vec_bytes) != len(raw_pieces) * stride:
            return None
        pieces: list[PieceMeta] = []
        vecs: list[array.array] = []
        by_id: dict[int, int] = {}
        for i, row in enumerate(raw_pieces):
            mid = int(row[0])
            pieces.append(PieceMeta(
                media_id=mid,
                kind=str(row[1] or "photo"),
                tier=str(row[2] or ""),
                desc=str(row[3] or ""),
                content_hash=str(row[4] or ""),
                script_id=str(row[5] or ""),
                script_seq=int(row[6] or 0),
                solo=int(row[7] or 0),
                shoot_folders=tuple(str(x) for x in (row[8] or ())),
                text_hash=str(row[9] or ""),
            ))
            arr = array.array("f")
            arr.frombytes(vec_bytes[i * stride:(i + 1) * stride])
            vecs.append(arr)
            by_id[mid] = i
        idx = _Index(
            account_id=aid,
            provider=str(header.get("provider") or DEFAULT_PROVIDER),
            model=str(header.get("model") or DEFAULT_MODEL),
            dim=dim,
            updated_at=str(header.get("updated_at") or ""),
            pieces=pieces,
            vecs=vecs,
            by_id=by_id,
            folder_sizes={str(k): int(v) for k, v in (header.get("folder_sizes") or {}).items()},
            mtime_ns=mtime_ns,
        )
        _index_cache[aid] = idx
        return idx
    except Exception:
        log.warning("vault_meaning load failed account=%s", aid, exc_info=True)
        return None


def status(account_id: str) -> dict[str, Any]:
    aid = str(account_id)
    path = _index_path(aid)
    idx = load_index(aid)
    if idx is None:
        return {
            "account_id": aid,
            "exists": False,
            "pieces": 0,
            "dim": 0,
            "provider": None,
            "model": None,
            "updated_at": None,
            "path": str(path),
        }
    return {
        "account_id": aid,
        "exists": True,
        "pieces": len(idx.pieces),
        "dim": idx.dim,
        "provider": idx.provider,
        "model": idx.model,
        "updated_at": idx.updated_at,
        "bytes": path.stat().st_size if path.is_file() else 0,
        "path": str(path),
    }


async def _load_live_pieces(account_id: str) -> tuple[list[tuple[PieceMeta, str]], dict[str, int]]:
    aid = str(account_id)
    async with get_session() as s:
        items = (await s.execute(
            select(
                VaultItem.media_id,
                VaultItem.kind,
                VaultItem.explicitness_tier,
                VaultItem.description,
                VaultItem.video_description,
                VaultItem.search_text,
                VaultItem.content_hash,
                VaultItem.script_id,
                VaultItem.script_seq,
                VaultItem.of_folder_ids,
                VaultItem.ai_fields_json,
                VaultItem.describe_status,
            ).where(
                VaultItem.account_id == aid,
                VaultItem.removed_at.is_(None),
                VaultItem.describe_status == "described",
            )
        )).all()
        folders = (await s.execute(
            select(VaultFolder.id, VaultFolder.of_list_id, VaultFolder.name)
            .where(VaultFolder.account_id == aid, VaultFolder.deleted_at.is_(None))
        )).all()
        folder_items = (await s.execute(
            select(VaultFolderItem.folder_id, VaultFolderItem.media_id)
            .where(VaultFolderItem.account_id == aid)
        )).all()

    vf_names: dict[int, str] = {}
    of_list_names: dict[int, str] = {}
    for fid, of_lid, name in folders:
        vf_names[int(fid)] = str(name or "")
        if of_lid is not None:
            of_list_names[int(of_lid)] = str(name or "")

    raw_members: dict[int, set[str]] = {}
    folder_counts: dict[str, int] = {}
    for fid, mid in folder_items:
        if _is_bulk_folder_name(vf_names.get(int(fid))):
            continue
        key = f"vf:{int(fid)}"
        raw_members.setdefault(int(mid), set()).add(key)
        folder_counts[key] = folder_counts.get(key, 0) + 1

    parsed_rows: list[tuple[Any, str]] = []
    for row in items:
        mid = int(row[0])
        kind = str(row[1] or "photo").strip().lower()
        text = _piece_text(kind, row[3], row[4], row[5])
        if not text:
            continue
        for of_lid in _parse_of_folder_ids(row[9]):
            if _is_bulk_folder_name(of_list_names.get(of_lid)):
                continue
            key = f"of:{of_lid}"
            if key not in raw_members.get(mid, ()):
                raw_members.setdefault(mid, set()).add(key)
                folder_counts[key] = folder_counts.get(key, 0) + 1
        parsed_rows.append((row, text))

    # Keep only shoot-sized folders (2..50 items) so huge catch-all buckets never
    # masquerade as a single shoot.
    shoot_sizes = {
        k: n for k, n in folder_counts.items()
        if _SHOOT_FOLDER_MIN <= n <= _SHOOT_FOLDER_MAX
    }

    out: list[tuple[PieceMeta, str]] = []
    for row, text in parsed_rows:
        mid = int(row[0])
        kind = str(row[1] or "photo").strip().lower()
        tier = str(row[2] or "").strip().lower()
        chash = str(row[6] or "").strip()
        script_id = str(row[7] or "").strip()
        script_seq = int(row[8] or 0)
        solo = _solo_flag(row[10])
        s_folders = tuple(sorted(
            (k for k in raw_members.get(mid, ()) if k in shoot_sizes),
            key=lambda k: (shoot_sizes[k], k),
        ))
        meta = PieceMeta(
            media_id=mid,
            kind=kind,
            tier=tier,
            desc=text[:_DESC_SNIPPET_CHARS],
            content_hash=chash,
            script_id=script_id,
            script_seq=script_seq,
            solo=solo,
            shoot_folders=s_folders,
            text_hash=_text_hash(text),
        )
        out.append((meta, text))
    out.sort(key=lambda pair: pair[0].media_id)
    return out, shoot_sizes


def _lock_for(account_id: str) -> asyncio.Lock:
    aid = str(account_id)
    lock = _refresh_locks.get(aid)
    if lock is None:
        lock = asyncio.Lock()
        _refresh_locks[aid] = lock
    return lock


async def refresh(
    account_id: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    aid = str(account_id)
    prov = str(provider or DEFAULT_PROVIDER).strip().lower()
    mdl = str(model or DEFAULT_MODEL).strip()
    t0 = time.perf_counter()

    async with _lock_for(aid):
        live, shoot_sizes = await _load_live_pieces(aid)
        existing = None if force else load_index(aid)
        reuse_map: dict[tuple[int, str], array.array] = {}
        if existing is not None and existing.provider == prov and existing.model == mdl:
            for p, v in zip(existing.pieces, existing.vecs):
                reuse_map[(p.media_id, p.text_hash)] = v

        to_embed_idx: list[int] = []
        to_embed_texts: list[str] = []
        vecs: list[array.array | None] = [None] * len(live)
        reused = 0
        for i, (meta, text) in enumerate(live):
            hit = reuse_map.get((meta.media_id, meta.text_hash))
            if hit is not None:
                vecs[i] = hit
                reused += 1
            else:
                to_embed_idx.append(i)
                to_embed_texts.append(text)

        embedded = 0
        if to_embed_texts:
            new_vecs = await embed_texts(
                aid, to_embed_texts, provider=prov, model=mdl,
                timeout_s=_BATCH_TIMEOUT_S,
            )
            for pos, vec in zip(to_embed_idx, new_vecs):
                if vec is not None:
                    vecs[pos] = vec
                    embedded += 1

        final_pieces: list[PieceMeta] = []
        final_vecs: list[array.array] = []
        by_id: dict[int, int] = {}
        dim = 0
        dropped = 0
        for (meta, _text), vec in zip(live, vecs):
            if vec is None:
                dropped += 1
                continue
            if dim == 0:
                dim = len(vec)
            if len(vec) != dim:
                dropped += 1
                continue
            by_id[meta.media_id] = len(final_pieces)
            final_pieces.append(meta)
            final_vecs.append(vec)

        if not final_pieces or dim == 0:
            return {
                "status": "empty",
                "account_id": aid,
                "provider": prov,
                "model": mdl,
                "pieces": len(live),
                "usable": 0,
                "embedded": embedded,
                "reused": reused,
                "dropped": dropped,
                "dim": 0,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }

        idx = _Index(
            account_id=aid,
            provider=prov,
            model=mdl,
            dim=dim,
            updated_at=datetime.utcnow().isoformat(timespec="seconds") + "Z",
            pieces=final_pieces,
            vecs=final_vecs,
            by_id=by_id,
            folder_sizes=shoot_sizes,
        )
        path = _save_index(idx)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        log.info(
            "vault_meaning refreshed account=%s model=%s usable=%d embedded=%d reused=%d dropped=%d dim=%d ms=%d",
            aid, mdl, len(final_pieces), embedded, reused, dropped, dim, elapsed_ms,
        )
        return {
            "status": "ok",
            "account_id": aid,
            "provider": prov,
            "model": mdl,
            "pieces": len(live),
            "usable": len(final_pieces),
            "embedded": embedded,
            "reused": reused,
            "dropped": dropped,
            "dim": dim,
            "path": str(path),
            "elapsed_ms": elapsed_ms,
        }


def maybe_refresh_bg(
    account_id: str,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> bool:
    aid = str(account_id)
    now = time.monotonic()
    if now - _bg_last_attempt.get(aid, 0.0) < _BG_REFRESH_COOLDOWN_S:
        return False
    _bg_last_attempt[aid] = now

    async def _run() -> None:
        try:
            await refresh(aid, provider=provider, model=model, force=False)
        except Exception:
            log.warning("vault_meaning bg refresh failed account=%s", aid, exc_info=True)

    try:
        asyncio.get_running_loop().create_task(_run())
        return True
    except RuntimeError:
        return False


async def _embed_query(
    account_id: str,
    query: str,
    *,
    provider: str,
    model: str,
) -> array.array | None:
    clean = " ".join(str(query or "").split()).strip()[:500]
    if not clean:
        return None
    ckey = (provider, model, clean.lower())
    now = time.monotonic()
    hit = _query_cache.get(ckey)
    if hit is not None and now - hit[0] < _QUERY_CACHE_TTL_S:
        _query_cache.move_to_end(ckey)
        return hit[1]
    vecs = await embed_texts(
        account_id, [clean], provider=provider, model=model, timeout_s=_QUERY_TIMEOUT_S,
    )
    vec = vecs[0] if vecs else None
    if vec is not None:
        _query_cache[ckey] = (now, vec)
        _query_cache.move_to_end(ckey)
        while len(_query_cache) > _QUERY_CACHE_MAX:
            _query_cache.popitem(last=False)
    return vec


async def rank(
    account_id: str,
    query: str,
    *,
    media_kind: str | None = None,
    exclude: Iterable[int] = (),
    company: bool = False,
    limit: int = 30,
    min_score: float = DEFAULT_MIN_SCORE,
    provider: str | None = None,
    model: str | None = None,
) -> list[Match]:
    aid = str(account_id)
    prov = str(provider or DEFAULT_PROVIDER).strip().lower()
    mdl = str(model or DEFAULT_MODEL).strip()
    idx = load_index(aid)
    if idx is None or idx.provider != prov or idx.model != mdl:
        maybe_refresh_bg(aid, provider=prov, model=mdl)
        if idx is None:
            return []
        # If an index exists for a prior model, still query with its model so
        # vector spaces match rather than returning nothing during a model swap.
        prov, mdl = idx.provider, idx.model

    try:
        qvec = await _embed_query(aid, query, provider=prov, model=mdl)
    except Exception:
        log.warning("vault_meaning query embed failed account=%s", aid, exc_info=True)
        return []
    if qvec is None or len(qvec) != idx.dim:
        return []

    excluded = {int(m) for m in exclude}
    want_kind = str(media_kind or "").strip().lower() or None
    scored: list[tuple[float, int]] = []
    for i, piece in enumerate(idx.pieces):
        if piece.media_id in excluded:
            continue
        if want_kind and piece.kind != want_kind:
            continue
        if not company and piece.solo < 0:
            continue
        score = sum(map(operator.mul, qvec, idx.vecs[i]))
        if score >= min_score:
            scored.append((score, i))
    scored.sort(key=lambda pair: pair[0], reverse=True)

    out: list[Match] = []
    seen_hashes: set[str] = set()
    for score, i in scored:
        piece = idx.pieces[i]
        if piece.content_hash and piece.content_hash in seen_hashes:
            continue
        if piece.content_hash:
            seen_hashes.add(piece.content_hash)
        out.append(Match(
            media_id=piece.media_id,
            score=float(score),
            kind=piece.kind,
            tier=piece.tier,
            desc=piece.desc,
            content_hash=piece.content_hash,
            script_id=piece.script_id,
            shoot_folders=piece.shoot_folders,
        ))
        if len(out) >= limit:
            break
    return out


def shoot_mates(
    account_id: str,
    anchor_media_id: int,
    *,
    allowed_ids: Iterable[int] | None = None,
    exclude: Iterable[int] = (),
    media_kind: str | None = "photo",
    max_tier_rank: int | None = None,
    tier_ranks: dict[str, int] | None = None,
    same_tier_only: bool = False,
    company: bool = False,
    limit: int = 8,
) -> list[int]:
    idx = load_index(str(account_id))
    if idx is None:
        return []
    pos = idx.by_id.get(int(anchor_media_id))
    if pos is None:
        return []
    anchor = idx.pieces[pos]
    anchor_vec = idx.vecs[pos]
    allowed = {int(m) for m in allowed_ids} if allowed_ids is not None else None
    excluded = {int(m) for m in exclude} | {anchor.media_id}
    want_kind = str(media_kind or "").strip().lower() or None
    t_ranks = tier_ranks or {"sfw": 0, "suggestive": 1, "explicit": 2, "hardcore": 3}
    anchor_rank = t_ranks.get(anchor.tier, 1)
    cap_rank = anchor_rank if max_tier_rank is None else min(anchor_rank, max_tier_rank)

    def _eligible(p: PieceMeta) -> bool:
        if p.media_id in excluded:
            return False
        if allowed is not None and p.media_id not in allowed:
            return False
        if want_kind and p.kind != want_kind:
            return False
        if not company and p.solo < 0:
            return False
        pr = t_ranks.get(p.tier, 1)
        if same_tier_only:
            if pr != anchor_rank:
                return False
        elif pr > cap_rank:
            return False
        return True

    cands: list[tuple[tuple, int, PieceMeta]] = []
    if anchor.script_id:
        for i, p in enumerate(idx.pieces):
            if p.script_id == anchor.script_id and _eligible(p):
                sim = sum(map(operator.mul, anchor_vec, idx.vecs[i]))
                cands.append(((0, abs(p.script_seq - anchor.script_seq), -sim, p.media_id), i, p))

    if not cands and anchor.shoot_folders:
        # Pick mates from the smallest shoot folder first to keep outfits coherent.
        folder_order = {f: rank_i for rank_i, f in enumerate(anchor.shoot_folders)}
        for i, p in enumerate(idx.pieces):
            if not p.shoot_folders or not _eligible(p):
                continue
            shared = [folder_order[f] for f in p.shoot_folders if f in folder_order]
            if not shared:
                continue
            sim = sum(map(operator.mul, anchor_vec, idx.vecs[i]))
            cands.append(((1, min(shared), -sim, p.media_id), i, p))

    cands.sort(key=lambda x: x[0])
    out: list[int] = []
    seen_hashes: set[str] = {anchor.content_hash} if anchor.content_hash else set()
    for _key, _i, p in cands:
        if p.content_hash and p.content_hash in seen_hashes:
            continue
        if p.content_hash:
            seen_hashes.add(p.content_hash)
        out.append(p.media_id)
        if len(out) >= limit:
            break
    return out


def similar_pieces(
    account_id: str,
    anchor_media_id: int,
    *,
    allowed_ids: Iterable[int] | None = None,
    exclude: Iterable[int] = (),
    media_kind: str | None = "photo",
    max_tier_rank: int | None = None,
    tier_ranks: dict[str, int] | None = None,
    same_tier_only: bool = False,
    company: bool = False,
    min_score: float = 0.0,
    limit: int = 12,
) -> list[int]:
    idx = load_index(str(account_id))
    if idx is None:
        return []
    pos = idx.by_id.get(int(anchor_media_id))
    if pos is None:
        return []
    anchor = idx.pieces[pos]
    anchor_vec = idx.vecs[pos]
    allowed = {int(m) for m in allowed_ids} if allowed_ids is not None else None
    excluded = {int(m) for m in exclude} | {anchor.media_id}
    want_kind = str(media_kind or "").strip().lower() or None
    t_ranks = tier_ranks or {"sfw": 0, "suggestive": 1, "explicit": 2, "hardcore": 3}
    anchor_rank = t_ranks.get(anchor.tier, 1)
    cap_rank = anchor_rank if max_tier_rank is None else min(anchor_rank, max_tier_rank)

    scored: list[tuple[float, PieceMeta]] = []
    for i, p in enumerate(idx.pieces):
        if p.media_id in excluded:
            continue
        if allowed is not None and p.media_id not in allowed:
            continue
        if want_kind and p.kind != want_kind:
            continue
        if not company and p.solo < 0:
            continue
        pr = t_ranks.get(p.tier, 1)
        if same_tier_only:
            if pr != anchor_rank:
                return_skip = True
            else:
                return_skip = False
            if return_skip:
                continue
        elif pr > cap_rank:
            continue
        sim = sum(map(operator.mul, anchor_vec, idx.vecs[i]))
        if sim >= min_score:
            scored.append((sim, p))
    scored.sort(key=lambda pair: (-pair[0], pair[1].media_id))

    out: list[int] = []
    seen_hashes: set[str] = {anchor.content_hash} if anchor.content_hash else set()
    for _sim, p in scored:
        if p.content_hash and p.content_hash in seen_hashes:
            continue
        if p.content_hash:
            seen_hashes.add(p.content_hash)
        out.append(p.media_id)
        if len(out) >= limit:
            break
    return out
