#!/usr/bin/env python3
"""ATTENDED Browserbase login smoke — one human-solved login attempt.

Creates a Browserbase session (proxyless by default, or through a registry
proxy), prints a LIVE-VIEW url for a human to watch + solve any Cloudflare /
2FA challenge, types the creator's own credentials into OnlyFans' real form,
then polls for the logged-in cookie. It PERSISTS NOTHING to the production
session pipeline — for a datacenter-IP test the egress IP is wrong for the
one-egress invariant, so this only proves the login lands.

Single attempt per run (re-run to retry) — never an unattended resubmit loop.

ENV:  BROWSERBASE_API_KEY, BROWSERBASE_PROJECT_ID, OF_EMAIL, OF_PASSWORD
ARGS: --proxy-label <label>   route through a registry proxy (needs paid plan)
      (omit for the proxyless datacenter-IP test)
"""
from __future__ import annotations
import argparse, json, os, sys, time, urllib.request, urllib.error
from pathlib import Path

_SERVICE = Path(__file__).resolve().parents[1]
if str(_SERVICE) not in sys.path:
    sys.path.insert(0, str(_SERVICE))
import proxies as proxy_registry  # noqa: E402
import remote_login as rl         # noqa: E402
import capture_session_proxy as cap  # noqa: E402

OF_HOME = "https://onlyfans.com/"
POLL_WINDOW_S = 270          # stay under Browserbase's 300s default session timeout
TICK_S = 3


def _bb(path: str, method: str = "GET", body: dict | None = None) -> dict:
    key = os.environ["BROWSERBASE_API_KEY"]
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"https://api.browserbase.com/v1{path}", data=data, method=method,
        headers={"X-BB-API-Key": key, "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def _live_view_url(session_id: str) -> str | None:
    try:
        dbg = _bb(f"/sessions/{session_id}/debug")
    except Exception as e:  # noqa: BLE001
        print(f"[!] could not fetch live-view url: {e}", flush=True)
        return None
    url = dbg.get("debuggerFullscreenUrl") or dbg.get("debuggerUrl")
    pages = dbg.get("pages") or []
    if not url and pages:
        url = pages[0].get("debuggerFullscreenUrl") or pages[0].get("debuggerUrl")
    return url


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy-label")
    args = ap.parse_args()

    rl._bb_env()  # fail loud on missing key/project
    email = os.environ.get("OF_EMAIL") or ""
    password = os.environ.get("OF_PASSWORD") or ""
    if not email or not password:
        raise SystemExit("[x] OF_EMAIL and OF_PASSWORD env vars are required")

    if args.proxy_label:
        p = proxy_registry.get_by_label(args.proxy_label)
        if p is None:
            raise SystemExit(f"[x] no proxy with label {args.proxy_label!r}")
        session = rl._bb_create_session(proxy_registry.proxy_url(p))
        print(f"[*] egress: proxy {args.proxy_label}", flush=True)
    else:
        proj = os.environ["BROWSERBASE_PROJECT_ID"]
        session = _bb("/sessions", "POST",
                      {"projectId": proj, "browserSettings": {"solveCaptchas": False}})
        print("[*] egress: Browserbase datacenter IP (proxyless test)", flush=True)

    sid = session.get("id")
    print(f"[*] session id: {sid}", flush=True)
    lv = _live_view_url(sid)
    print(f"LIVEVIEW: {lv}", flush=True)
    print("    ^ open this to watch and solve any Cloudflare / 2FA challenge", flush=True)

    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.connect_over_cdp(session["connectUrl"])
        try:
            ctx = browser.contexts[0]
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            try:
                page.goto(OF_HOME, wait_until="domcontentloaded", timeout=45000)
            except Exception as e:  # noqa: BLE001
                print(f"[!] nav error (continuing): {e}", flush=True)
            time.sleep(4)
            print("[*] typing credentials ...", flush=True)
            rl._type_credentials(page, email, password)

            deadline = time.time() + POLL_WINDOW_S
            last = None
            while time.time() < deadline:
                ok, uid = cap._logged_in(ctx)
                if ok:
                    print(f"\n==> LOGIN: SUCCESS  uid={uid}", flush=True)
                    names = sorted({c.get('name') for c in ctx.cookies() if c.get('name')})
                    print(f"[*] cookies present: {', '.join(names)}", flush=True)
                    print("[*] (not persisted — datacenter-IP test)", flush=True)
                    return 0
                if rl._detect_challenge(page):
                    state = "CHALLENGE — solve it in the live-view"
                elif rl._detect_otp(page):
                    state = "OTP — enter the 2FA code in the live-view"
                else:
                    state = "waiting for OnlyFans ..."
                if state != last:
                    print(f"[*] {state}", flush=True)
                    last = state
                time.sleep(TICK_S)
            print("\n==> LOGIN: TIMEOUT (no auth cookie within the window)", flush=True)
            return 1
        finally:
            try:
                browser.close()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    raise SystemExit(main())
