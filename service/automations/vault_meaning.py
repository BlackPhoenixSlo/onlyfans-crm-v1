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
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from sqlalchemy import select

import llm_client
import llm_external
import vault_describe_jev
import vault_scripts
from db.engine import get_session
from db.models import VaultFolder, VaultFolderItem, VaultItem
from jsonsafe import load_json

log = logging.getLogger("of-relay.automation.vault_meaning")

DEFAULT_PROVIDER = "deepinfra"
DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_MIN_SCORE = 0.30
SUPPORTED_PROVIDERS = ("deepinfra",)

_BATCH_SIZE = 64
_BATCH_TIMEOUT_S = 30.0
_QUERY_TIMEOUT_S = 4.0
_MAX_TEXT_CHARS = 1200
_DESC_SNIPPET_CHARS = 240
_SHOOT_FOLDER_MIN = 2
_SHOOT_FOLDER_MAX = 50
_INDEX_CACHE_MAX = 64
_QUERY_CACHE_MAX = 256
_QUERY_CACHE_TTL_S = 600.0
_QUERY_BACKOFF_S = 30.0
_INDEX_STALE_S = 3600.0
_BG_REFRESH_COOLDOWN_S = 900.0
_BAD_INDEX_WARN_COOLDOWN_S = 300.0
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


_cache_lock = threading.Lock()
_index_cache: OrderedDict[str, _Index] = OrderedDict()
_bad_index_mtime: OrderedDict[str, tuple[int, float]] = OrderedDict()
_query_cache: OrderedDict[tuple[str, str, str], tuple[float, array.array]] = OrderedDict()
_query_backoff_until: OrderedDict[str, float] = OrderedDict()
_refresh_locks: dict[str, asyncio.Lock] = {}
_bg_last_attempt: OrderedDict[str, float] = OrderedDict()
_bg_tasks: set[asyncio.Task[Any]] = set()


def _bounded_set(d: OrderedDict, key: Any, val: Any, limit: int) -> None:
    d[key] = val
    d.move_to_end(key)
    while len(d) > limit:
        d.popitem(last=False)


def _store_dir() -> Path:
    explicit = os.environ.get("VAULT_MEANING_DIR", "").strip()
    if explicit:
        return Path(explicit)
    # Persist inside the bind-mounted VAULT_IMAGE_DIR so embeddings survive
    # container rebuilds without compose edits.
    img_dir = os.environ.get("VAULT_IMAGE_DIR", "").strip()
    if img_dir:
        return Path(img_dir) / "_meaning"
    return Path(__file__).resolve().parent.parent / "vault_meaning"


def _index_path(account_id: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(account_id))
    return _store_dir() / f"{safe}.vmb.gz"


def clear_cache(account_id: str | None = None) -> None:
    with _cache_lock:
        if account_id is None:
            _index_cache.clear()
            _bad_index_mtime.clear()
            _query_cache.clear()
            _query_backoff_until.clear()
            _bg_last_attempt.clear()
        else:
            aid = str(account_id)
            _index_cache.pop(aid, None)
            _bad_index_mtime.pop(aid, None)
            _query_backoff_until.pop(aid, None)
            _bg_last_attempt.pop(aid, None)


def _normalize(vec: list[float] | array.array) -> array.array | None:
    arr = array.array("f", vec)
    norm = math.sqrt(sum(map(operator.mul, arr, arr)))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    inv = 1.0 / norm
    return array.array("f", (x * inv for x in arr))


def _piece_text(kind: str | None, description: str | None,
                video_description: str | None, search_text: str | None,
                ai_fields_json: str | None = None) -> str:
    k = str(kind or "").strip().lower()
    facets = vault_describe_jev.visual_facets(load_json(ai_fields_json, {}) or {})
    parts: list[str] = []
    seen_low: set[str] = set()
    for raw in (video_description, description, facets, search_text):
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
    jev = fields.get("_jev")
    if isinstance(jev, dict) and jev.get("status") == "ok":
        pc = str((jev.get("tags") or {}).get("people_count") or "")
        if pc == "one":
            return 1
        if pc == "two_or_more":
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


async def embed_texts(
    account_id: str,
    texts: list[str],
    *,
    provider: str = DEFAULT_PROVIDER,
    model: str = DEFAULT_MODEL,
    timeout_s: float = _BATCH_TIMEOUT_S,
    max_attempts: int = 3,
    purpose: str = "vault_meaning_embed",
) -> list[array.array | None]:
    if not texts:
        return []
    prov_name = str(provider or DEFAULT_PROVIDER).strip().lower()
    if prov_name not in SUPPORTED_PROVIDERS:
        raise llm_client.LLMConfigError(f"unsupported embedding provider {prov_name!r}")
    out: list[array.array | None] = [None] * len(texts)
    for start in range(0, len(texts), _BATCH_SIZE):
        batch = texts[start:start + _BATCH_SIZE]
        est_mc = max(5, len(batch))
        payload, _ms = await llm_external.post_external_json(
            provider=prov_name,
            path="/embeddings",
            payload={"model": model, "input": batch},
            purpose=purpose,
            account_id=str(account_id),
            model=model,
            timeout_s=timeout_s,
            max_attempts=max_attempts,
            est_millicents=est_mc,
        )
        data = payload.get("data") or []
        for item in data:
            if not isinstance(item, dict):
                continue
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
    aid = str(idx.account_id)
    with _cache_lock:
        _bad_index_mtime.pop(aid, None)
        _bounded_set(_index_cache, aid, idx, _INDEX_CACHE_MAX)
    return path


def _invalidate_disk_index(account_id: str) -> None:
    aid = str(account_id)
    with _cache_lock:
        _index_cache.pop(aid, None)
        _bad_index_mtime.pop(aid, None)
    path = _index_path(aid)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def load_index(account_id: str) -> _Index | None:
    aid = str(account_id)
    path = _index_path(aid)
    if not path.is_file():
        with _cache_lock:
            _index_cache.pop(aid, None)
            _bad_index_mtime.pop(aid, None)
        return None
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return None
    with _cache_lock:
        cached = _index_cache.get(aid)
        if cached is not None and cached.mtime_ns == mtime_ns:
            _index_cache.move_to_end(aid)
            return cached
        bad = _bad_index_mtime.get(aid)
        if bad is not None and bad[0] == mtime_ns:
            return None
    try:
        with gzip.open(path, "rb") as gz:
            magic = gz.read(4)
            if magic != _INDEX_MAGIC:
                raise ValueError("bad index magic")
            hdr_len_bytes = gz.read(4)
            if len(hdr_len_bytes) != 4:
                raise ValueError("truncated index header length")
            hdr_len = struct.unpack("<I", hdr_len_bytes)[0]
            header = json.loads(gz.read(hdr_len).decode("utf-8"))
            dim = int(header["dim"])
            raw_pieces = header.get("pieces") or []
            vec_bytes = gz.read()
        stride = dim * 4
        if dim <= 0 or len(vec_bytes) != len(raw_pieces) * stride:
            raise ValueError("corrupt index vector payload")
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
        with _cache_lock:
            _bad_index_mtime.pop(aid, None)
            _bounded_set(_index_cache, aid, idx, _INDEX_CACHE_MAX)
        return idx
    except Exception as e:
        now = time.monotonic()
        should_warn = False
        with _cache_lock:
            prev_bad = _bad_index_mtime.get(aid)
            if prev_bad is None or now - prev_bad[1] >= _BAD_INDEX_WARN_COOLDOWN_S:
                should_warn = True
            _bounded_set(_bad_index_mtime, aid, (mtime_ns, now), _INDEX_CACHE_MAX)
            _index_cache.pop(aid, None)
        if should_warn:
            log.warning("vault_meaning load failed account=%s: %s", aid, e)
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
        text = _piece_text(kind, row[3], row[4], row[5], row[10])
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
        if len(_refresh_locks) >= _INDEX_CACHE_MAX:
            for k in list(_refresh_locks):
                if not _refresh_locks[k].locked():
                    _refresh_locks.pop(k, None)
                if len(_refresh_locks) < _INDEX_CACHE_MAX:
                    break
        lock = asyncio.Lock()
        _refresh_locks[aid] = lock
    return lock


def _refresh_result(
    status: str, *, aid: str, prov: str, mdl: str, t0: float,
    pieces: int = 0, usable: int = 0, embedded: int = 0,
    reused: int = 0, dropped: int = 0, dim: int = 0, **extra: Any,
) -> dict[str, Any]:
    return {
        "status": status, "account_id": aid, "provider": prov, "model": mdl,
        "pieces": pieces, "usable": usable, "embedded": embedded,
        "reused": reused, "dropped": dropped, "dim": dim,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        **extra,
    }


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
        if not live:
            await asyncio.to_thread(_invalidate_disk_index, aid)
            return _refresh_result("empty", aid=aid, prov=prov, mdl=mdl, t0=t0)

        existing = None if force else await asyncio.to_thread(load_index, aid)
        reuse_map: dict[tuple[int, str], array.array] = {}
        expected_dim = 0
        if existing is not None and existing.provider == prov and existing.model == mdl:
            expected_dim = existing.dim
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
            new_dims = {len(v) for v in new_vecs if v is not None and len(v) > 0}
            if len(new_dims) > 1:
                log.warning("vault_meaning mixed dims account=%s expected=%d got=%s — keeping prior index",
                            aid, expected_dim, sorted(new_dims))
                return _refresh_result("error", aid=aid, prov=prov, mdl=mdl, t0=t0,
                                       pieces=len(live), reused=reused, dropped=len(to_embed_texts),
                                       dim=expected_dim, error="dim_mismatch")
            if expected_dim > 0 and new_dims and next(iter(new_dims)) != expected_dim:
                new_dim = next(iter(new_dims))
                if reused > 0:
                    full_vecs = await embed_texts(
                        aid, [text for _m, text in live], provider=prov, model=mdl,
                        timeout_s=_BATCH_TIMEOUT_S,
                    )
                    full_dims = {len(v) for v in full_vecs if v is not None and len(v) > 0}
                    # Require COMPLETE, dimension-consistent embeddings before replacing a valid index.
                    if (len(full_vecs) != len(live)
                            or any(v is None for v in full_vecs)
                            or full_dims != {new_dim}):
                        log.warning("vault_meaning incomplete dim-shift rebuild account=%s expected=%d got=%s — keeping prior index",
                                    aid, expected_dim, sorted(full_dims or new_dims))
                        return _refresh_result("error", aid=aid, prov=prov, mdl=mdl, t0=t0,
                                               pieces=len(live), reused=reused, dropped=len(live),
                                               dim=expected_dim, error="dim_mismatch")
                    vecs, reused, embedded, expected_dim = full_vecs, 0, len(full_vecs), new_dim
                else:
                    expected_dim = new_dim
                    for pos, vec in zip(to_embed_idx, new_vecs):
                        if vec is not None:
                            vecs[pos] = vec
                            embedded += 1
            else:
                for pos, vec in zip(to_embed_idx, new_vecs):
                    if vec is not None:
                        vecs[pos] = vec
                        embedded += 1

        final_pieces: list[PieceMeta] = []
        final_vecs: list[array.array] = []
        by_id: dict[int, int] = {}
        dim = expected_dim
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
            return _refresh_result("error", aid=aid, prov=prov, mdl=mdl, t0=t0,
                                   pieces=len(live), embedded=embedded, reused=reused,
                                   dropped=dropped, error="no_usable_embeddings")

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
        path = await asyncio.to_thread(_save_index, idx)
        res = _refresh_result("ok", aid=aid, prov=prov, mdl=mdl, t0=t0,
                              pieces=len(live), usable=len(final_pieces),
                              embedded=embedded, reused=reused, dropped=dropped,
                              dim=dim, path=str(path))
        log.info("vault_meaning refreshed account=%s model=%s usable=%d embedded=%d reused=%d dropped=%d dim=%d ms=%d",
                 aid, mdl, len(final_pieces), embedded, reused, dropped, dim, res["elapsed_ms"])
        return res


def _is_index_stale(idx: _Index) -> bool:
    if not idx.updated_at:
        return True
    try:
        dt = datetime.fromisoformat(idx.updated_at.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).total_seconds() >= _INDEX_STALE_S
    except Exception:
        return True


def maybe_refresh_bg(
    account_id: str,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> bool:
    aid = str(account_id)
    now = time.monotonic()
    with _cache_lock:
        last = _bg_last_attempt.get(aid)
        if last is not None and now - last < _BG_REFRESH_COOLDOWN_S:
            return False
        _bounded_set(_bg_last_attempt, aid, now, _INDEX_CACHE_MAX * 2)

    async def _run() -> None:
        try:
            await refresh(aid, provider=provider, model=model, force=False)
        except Exception:
            log.warning("vault_meaning bg refresh failed account=%s", aid, exc_info=True)

    try:
        task = asyncio.get_running_loop().create_task(_run())
        _bg_tasks.add(task)
        task.add_done_callback(_bg_tasks.discard)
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
    aid = str(account_id)
    with _cache_lock:
        hit = _query_cache.get(ckey)
        if hit is not None and now - hit[0] < _QUERY_CACHE_TTL_S:
            _query_cache.move_to_end(ckey)
            return hit[1]
        until = _query_backoff_until.get(aid)
        if until is not None and now < until:
            return None
    try:
        vecs = await embed_texts(
            aid, [clean], provider=provider, model=model,
            timeout_s=_QUERY_TIMEOUT_S, max_attempts=1,
            purpose="vault_meaning_query",
        )
    except Exception:
        with _cache_lock:
            _bounded_set(_query_backoff_until, aid, time.monotonic() + _QUERY_BACKOFF_S,
                         _INDEX_CACHE_MAX * 2)
        raise
    vec = vecs[0] if vecs else None
    if vec is not None:
        with _cache_lock:
            _bounded_set(_query_cache, ckey, (now, vec), _QUERY_CACHE_MAX)
    return vec


def _score_rank(
    idx: _Index,
    qvec: array.array,
    *,
    want_kind: str | None,
    excluded: set[int],
    company: bool,
    min_score: float,
    limit: int,
) -> list[Match]:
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
    idx = await asyncio.to_thread(load_index, aid)
    if idx is None or idx.provider != prov or idx.model != mdl:
        maybe_refresh_bg(aid, provider=prov, model=mdl)
        return []
    if _is_index_stale(idx):
        maybe_refresh_bg(aid, provider=prov, model=mdl)

    try:
        qvec = await _embed_query(aid, query, provider=prov, model=mdl)
    except Exception:
        log.warning("vault_meaning query embed failed account=%s", aid, exc_info=True)
        return []
    if qvec is None or len(qvec) != idx.dim:
        return []

    excluded = {int(m) for m in exclude}
    want_kind = str(media_kind or "").strip().lower() or None
    return await asyncio.to_thread(
        _score_rank, idx, qvec,
        want_kind=want_kind, excluded=excluded,
        company=company, min_score=min_score, limit=limit,
    )


_DEFAULT_TIER_RANKS = {"sfw": 0, "suggestive": 1, "explicit": 2, "hardcore": 3}


def _neighbor_setup(
    account_id: str,
    anchor_media_id: int,
    *,
    allowed_ids: Iterable[int] | None,
    exclude: Iterable[int],
    media_kind: str | None,
    max_tier_rank: int | None,
    tier_ranks: dict[str, int] | None,
    same_tier_only: bool,
    company: bool,
) -> tuple[_Index, PieceMeta, array.array, Any] | None:
    idx = load_index(str(account_id))
    if idx is None:
        return None
    pos = idx.by_id.get(int(anchor_media_id))
    if pos is None:
        return None
    anchor = idx.pieces[pos]
    allowed = {int(m) for m in allowed_ids} if allowed_ids is not None else None
    excluded = {int(m) for m in exclude} | {anchor.media_id}
    want_kind = str(media_kind or "").strip().lower() or None
    t_ranks = tier_ranks or _DEFAULT_TIER_RANKS
    anchor_rank = t_ranks.get(anchor.tier, 1)
    cap_rank = anchor_rank if max_tier_rank is None else min(anchor_rank, max_tier_rank)

    def _eligible(p: PieceMeta) -> bool:
        if p.media_id in excluded or (allowed is not None and p.media_id not in allowed):
            return False
        if (want_kind and p.kind != want_kind) or (not company and p.solo < 0):
            return False
        pr = t_ranks.get(p.tier, 1)
        return (pr == anchor_rank) if same_tier_only else (pr <= cap_rank)

    return idx, anchor, idx.vecs[pos], _eligible


def _dedup_piece_ids(
    pieces: Iterable[PieceMeta],
    *,
    anchor_hash: str,
    exclude_hashes: Iterable[str],
    limit: int,
) -> list[int]:
    out: list[int] = []
    seen_hashes: set[str] = {str(h) for h in exclude_hashes if h}
    if anchor_hash:
        seen_hashes.add(anchor_hash)
    for p in pieces:
        if p.content_hash and p.content_hash in seen_hashes:
            continue
        if p.content_hash:
            seen_hashes.add(p.content_hash)
        out.append(p.media_id)
        if len(out) >= limit:
            break
    return out


def shoot_mates(
    account_id: str,
    anchor_media_id: int,
    *,
    allowed_ids: Iterable[int] | None = None,
    exclude: Iterable[int] = (),
    exclude_hashes: Iterable[str] = (),
    media_kind: str | None = "photo",
    max_tier_rank: int | None = None,
    tier_ranks: dict[str, int] | None = None,
    same_tier_only: bool = False,
    company: bool = False,
    limit: int = 8,
) -> list[int]:
    ctx = _neighbor_setup(
        account_id, anchor_media_id, allowed_ids=allowed_ids, exclude=exclude,
        media_kind=media_kind, max_tier_rank=max_tier_rank, tier_ranks=tier_ranks,
        same_tier_only=same_tier_only, company=company,
    )
    if ctx is None:
        return []
    idx, anchor, anchor_vec, _eligible = ctx

    cands: list[tuple[tuple, PieceMeta]] = []
    if anchor.script_id:
        for i, p in enumerate(idx.pieces):
            if p.script_id == anchor.script_id and _eligible(p):
                sim = sum(map(operator.mul, anchor_vec, idx.vecs[i]))
                cands.append(((0, abs(p.script_seq - anchor.script_seq), -sim, p.media_id), p))
    if not cands and anchor.shoot_folders:
        # Pick mates from the smallest shoot folder first to keep outfits coherent.
        folder_order = {f: rank_i for rank_i, f in enumerate(anchor.shoot_folders)}
        for i, p in enumerate(idx.pieces):
            if not p.shoot_folders or not _eligible(p):
                continue
            shared = [folder_order[f] for f in p.shoot_folders if f in folder_order]
            if shared:
                sim = sum(map(operator.mul, anchor_vec, idx.vecs[i]))
                cands.append(((1, min(shared), -sim, p.media_id), p))
    cands.sort(key=lambda x: x[0])
    return _dedup_piece_ids(
        (p for _k, p in cands), anchor_hash=anchor.content_hash,
        exclude_hashes=exclude_hashes, limit=limit,
    )


async def shoot_mates_async(account_id: str, anchor_media_id: int, **kwargs: Any) -> list[int]:
    return await asyncio.to_thread(shoot_mates, account_id, anchor_media_id, **kwargs)


def similar_pieces(
    account_id: str,
    anchor_media_id: int,
    *,
    allowed_ids: Iterable[int] | None = None,
    exclude: Iterable[int] = (),
    exclude_hashes: Iterable[str] = (),
    media_kind: str | None = "photo",
    max_tier_rank: int | None = None,
    tier_ranks: dict[str, int] | None = None,
    same_tier_only: bool = False,
    company: bool = False,
    min_score: float = 0.0,
    limit: int = 12,
) -> list[int]:
    ctx = _neighbor_setup(
        account_id, anchor_media_id, allowed_ids=allowed_ids, exclude=exclude,
        media_kind=media_kind, max_tier_rank=max_tier_rank, tier_ranks=tier_ranks,
        same_tier_only=same_tier_only, company=company,
    )
    if ctx is None:
        return []
    idx, anchor, anchor_vec, _eligible = ctx

    scored = [
        (sim, p)
        for i, p in enumerate(idx.pieces)
        if _eligible(p) and (sim := sum(map(operator.mul, anchor_vec, idx.vecs[i]))) >= min_score
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1].media_id))
    return _dedup_piece_ids(
        (p for _s, p in scored), anchor_hash=anchor.content_hash,
        exclude_hashes=exclude_hashes, limit=limit,
    )


async def similar_pieces_async(account_id: str, anchor_media_id: int, **kwargs: Any) -> list[int]:
    return await asyncio.to_thread(similar_pieces, account_id, anchor_media_id, **kwargs)
