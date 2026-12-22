"""service/llm_external.py — metered, tenant-scoped JSON POST for non-chat endpoints.

Shared transport for TypeSafe Jev (`_jev_ask`) and DeepInfra embeddings
(`vault_meaning`). Reuses `llm_client`'s fail-closed tenant key resolution,
atomic daily-cap reservation, and `grok_calls` audit logging while enforcing
ONE end-to-end wall-clock deadline across pre-flight DB lookups and HTTP retries.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from typing import Any

import httpx

import llm_client
from llm_providers import PROVIDERS

log = logging.getLogger("of-relay.llm_external")


async def _release_and_finalize(
    *,
    call_id: int | None,
    day: str,
    account_id: str | None,
    reserve_mc: int,
    now: datetime,
    provider: str,
    payload: dict[str, Any],
    msg: str,
    t0: float,
    status: int | None = None,
) -> None:
    latency_ms = int(round((time.monotonic() - t0) * 1000))
    await llm_client._finalize_call(
        call_id,
        status="error",
        error_text=msg[:2000],
        latency_ms=latency_ms,
        prompt_json=llm_client._redacted_json(payload),
    )
    await llm_client._adjust_daily(day, account_id, -reserve_mc, -1, now, provider)
    log.warning("llm_external: %s failed status=%s latency=%dms: %s",
                provider, status, latency_ms, msg[:200])


async def _fail_call(**kw: Any) -> None:
    await _release_and_finalize(**kw)
    raise llm_client.LLMHTTPError(kw["msg"], status=kw.get("status"))


def _remaining(deadline: float, provider: str, budget_s: float) -> float:
    rem = deadline - time.monotonic()
    if rem <= 0.05:
        raise llm_client.LLMHTTPError(f"{provider} deadline exceeded ({budget_s:.1f}s)")
    return rem


async def post_external_json(
    *,
    provider: str,
    path: str,
    payload: dict[str, Any],
    purpose: str,
    account_id: str | None,
    model: str,
    fan_id: int | None = None,
    timeout_s: float = 4.0,
    max_attempts: int = 1,
    est_millicents: int = 10,
) -> tuple[dict[str, Any], int]:
    """POST JSON to a registered provider with cap reservation, audit, and one deadline."""
    prov = PROVIDERS.get(str(provider or "").strip().lower())
    if prov is None:
        raise llm_client.LLMConfigError(f"unknown provider {provider!r}")

    budget_s = max(0.5, float(timeout_s))
    t0 = time.monotonic()
    deadline = t0 + budget_s

    try:
        api_key = await asyncio.wait_for(
            llm_client._tenant_api_key(account_id, prov, purpose),
            timeout=_remaining(deadline, prov.name, budget_s),
        )
    except asyncio.TimeoutError as e:
        raise llm_client.LLMHTTPError(f"{prov.name} deadline exceeded ({budget_s:.1f}s)") from e

    url = f"{prov.base_url.rstrip('/')}/{path.lstrip('/')}"
    endpoint = httpx.URL(url).path
    now = datetime.utcnow()
    day = now.strftime("%Y-%m-%d")
    reserve_mc = max(0, int(est_millicents))

    try:
        cap_mc = await asyncio.wait_for(
            llm_client._get_cap_cents(account_id),
            timeout=_remaining(deadline, prov.name, budget_s),
        ) * llm_client._MILLICENTS_PER_CENT
        await asyncio.wait_for(
            llm_client._reserve(day, account_id, reserve_mc, cap_mc, now, prov.name),
            timeout=_remaining(deadline, prov.name, budget_s),
        )
    except asyncio.TimeoutError as e:
        raise llm_client.LLMHTTPError(f"{prov.name} deadline exceeded ({budget_s:.1f}s)") from e

    call_id: int | None = None
    reserved = True
    try:
        try:
            call_id = await asyncio.wait_for(
                llm_client._insert_pending_call(
                    purpose=purpose, provider=prov.name, account_id=account_id,
                    fan_id=fan_id, model=model, endpoint=endpoint,
                    temperature=0.0, request_body=payload, now=now,
                ),
                timeout=_remaining(deadline, prov.name, budget_s),
            )
        except asyncio.TimeoutError:
            reserved = False
            await _fail_call(
                call_id=None, day=day, account_id=account_id,
                reserve_mc=reserve_mc, now=now, provider=prov.name,
                payload=payload, t0=t0,
                msg=f"{prov.name} deadline exceeded ({budget_s:.1f}s)",
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        attempts = max(1, int(max_attempts))
        fail_ctx = dict(
            call_id=call_id, day=day, account_id=account_id,
            reserve_mc=reserve_mc, now=now, provider=prov.name,
            payload=payload, t0=t0,
        )

        data: dict[str, Any] | None = None
        for attempt in range(attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                reserved = False
                await _fail_call(**fail_ctx, msg=f"{prov.name} deadline exceeded ({budget_s:.1f}s)")

            last = attempt + 1 >= attempts
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(remaining)) as client:
                    resp = await asyncio.wait_for(
                        client.post(url, headers=headers, json=payload),
                        timeout=remaining,
                    )
                if resp.status_code >= 400:
                    snippet = (resp.text or "")[:500]
                    msg = f"{prov.name} HTTP {resp.status_code}: {snippet}"
                    if resp.status_code in llm_client._RETRYABLE_STATUS and not last:
                        left = deadline - time.monotonic()
                        delay = min(0.5 * (attempt + 1), max(0.0, left - 0.8))
                        if left >= 1.2 and delay > 0:
                            await asyncio.sleep(delay)
                            continue
                    reserved = False
                    await _fail_call(**fail_ctx, msg=msg, status=resp.status_code)
                parsed = resp.json()
                if not isinstance(parsed, dict):
                    raise ValueError(f"expected JSON object, got {type(parsed).__name__}")
                data = parsed
                break
            except llm_client.LLMHTTPError:
                raise
            except (httpx.RequestError, asyncio.TimeoutError, ValueError) as e:
                left = deadline - time.monotonic()
                if not last and left >= 1.2:
                    delay = min(0.5 * (attempt + 1), max(0.0, left - 0.8))
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                reserved = False
                await _fail_call(**fail_ctx, msg=f"{prov.name} request error: {type(e).__name__}: {e}")

        if data is None:
            reserved = False
            await _fail_call(**fail_ctx, msg=f"{prov.name} empty response")

        latency_ms = int(round((time.monotonic() - t0) * 1000))
        reserved = False
        await llm_client._finalize_call(
            call_id, status="done", latency_ms=latency_ms, cost_cents=reserve_mc,
        )
        return data, latency_ms
    except asyncio.CancelledError:
        if reserved:
            await asyncio.shield(_release_and_finalize(
                call_id=call_id, day=day, account_id=account_id,
                reserve_mc=reserve_mc, now=now, provider=prov.name,
                payload=payload, t0=t0, msg=f"{prov.name} cancelled",
            ))
        raise
