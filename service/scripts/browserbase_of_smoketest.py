#!/usr/bin/env python3
"""SMOKE TEST — can OnlyFans' login page render through a Browserbase remote
Chromium driven over CDP, or does Cloudflare hard-block it?

WHY THIS EXISTS (the go/no-go gate)
-----------------------------------
onlyfans.com sits behind Cloudflare. The repo's own desktop capture code
deliberately AVOIDS CDP because OF's Cloudflare detects an attached DevTools
debugger (debugger.attach / Runtime.enable) and hard-blocks it with a blank
challenge window. Browserbase is driven ENTIRELY over CDP (connect_over_cdp =
a CDP client is attached), so there is a REAL risk the OF login page renders
blank / Cloudflare-blocks. Counterpoint: Browserbase runs real headful patched
Chrome and markets stealth against Cloudflare. Unknown until tested LIVE. This
script is that test.

WHAT IT DOES
------------
  1. Reads the Browserbase creds from the env (never hardcoded).
  2. Resolves a proxy — by registry label (proxies.py) or an inline URL.
  3. Creates a Browserbase session through that proxy as an EXTERNAL egress
     (one egress; solveCaptchas DISABLED) — reusing remote_login._bb_create_session
     so the payload is byte-identical to the real login path.
  4. connect_over_cdp, navigates to https://onlyfans.com/, waits, and reports
     whether the LOGIN FORM rendered (email input present) or Cloudflare blocked
     it (reusing remote_login._detect_challenge + an empty-body check).
  5. Prints a clear PASS / BLOCKED / INCONCLUSIVE verdict and exits non-zero on
     anything but PASS.

It touches NO DB and writes NOTHING — pure connectivity probe.

REQUIRED ENV
------------
  BROWSERBASE_API_KEY       Browserbase API key (X-BB-API-Key header)
  BROWSERBASE_PROJECT_ID    Browserbase project id (passed explicitly)

USAGE
-----
  export BROWSERBASE_API_KEY=bb_live_...
  export BROWSERBASE_PROJECT_ID=...
  # proxy from the registry:
  ./venv/bin/python service/scripts/browserbase_of_smoketest.py --proxy-label hu-1
  # or an inline proxy URL:
  ./venv/bin/python service/scripts/browserbase_of_smoketest.py \\
      --proxy http://user:pass@host:12323
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make service modules importable when run from the repo root OR anywhere.
_SERVICE = Path(__file__).resolve().parents[1]
if str(_SERVICE) not in sys.path:
    sys.path.insert(0, str(_SERVICE))

import proxies as proxy_registry  # noqa: E402
import remote_login as rl  # noqa: E402

OF_HOME = "https://onlyfans.com/"
_EMAIL_SELECTORS = rl._EMAIL_SELECTORS
NAV_TIMEOUT_MS = 45_000
SETTLE_S = 6


def _resolve_proxy(args) -> str:
    """Return a proxy URL from --proxy (inline) or --proxy-label (registry)."""
    if args.proxy:
        return args.proxy
    if args.proxy_label:
        p = proxy_registry.get_by_label(args.proxy_label)
        if p is None:
            raise SystemExit(f"[x] no proxy with label {args.proxy_label!r} in the registry")
        return proxy_registry.proxy_url(p)
    raise SystemExit("[x] one of --proxy or --proxy-label is required")


def _has_email_input(page) -> bool:
    for sel in _EMAIL_SELECTORS:
        try:
            if page.query_selector(sel):
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _body_is_blank(page) -> bool:
    try:
        text = page.evaluate("() => (document.body && document.body.innerText || '').trim()")
        return len(text or "") < 20
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Browserbase + OnlyFans CDP connectivity smoke test")
    ap.add_argument("--proxy", help="inline proxy URL (scheme://user:pass@host:port)")
    ap.add_argument("--proxy-label", help="registry label of the proxy to route through")
    args = ap.parse_args()

    # Fail loud + early on missing creds (same gate the real login uses).
    rl._bb_env()
    proxy_url = _resolve_proxy(args)
    print(f"[*] proxy egress: {_redact(proxy_url)}")

    print("[*] creating Browserbase session (external proxy, solveCaptchas=false)...")
    session = rl._bb_create_session(proxy_url)
    print(f"[*] session id: {session.get('id')}")

    from playwright.sync_api import sync_playwright
    verdict = "INCONCLUSIVE"
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(session["connectUrl"])
        try:
            context = browser.contexts[0]
            page = context.pages[0] if context.pages else context.new_page()
            print(f"[*] navigating to {OF_HOME} over CDP ...")
            try:
                page.goto(OF_HOME, wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
            except Exception as e:  # noqa: BLE001
                print(f"[!] navigation error (continuing to inspect): {e}")
            time.sleep(SETTLE_S)

            challenge = rl._detect_challenge(page)
            email = _has_email_input(page)
            blank = _body_is_blank(page)
            print(f"[*] detect_challenge={challenge}  email_input={email}  body_blank={blank}")

            if email and not challenge:
                verdict = "PASS"
            elif challenge or blank:
                verdict = "BLOCKED"
            else:
                verdict = "INCONCLUSIVE"
        finally:
            try:
                browser.close()
            except Exception:  # noqa: BLE001
                pass

    print()
    print(f"==> VERDICT: {verdict}")
    if verdict == "PASS":
        print("    OnlyFans' login form rendered through Browserbase's CDP-driven Chromium.")
        print("    Cloudflare did NOT hard-block the attached debugger. Backend is viable.")
    elif verdict == "BLOCKED":
        print("    OnlyFans/Cloudflare blocked the CDP-driven session (challenge / blank body).")
        print("    This is the expected CDP hard-block risk. Backend is NOT viable as-is.")
    else:
        print("    Neither a clear login form nor a clear block — inspect manually (OF may have")
        print("    redirected, or the proxy/session is slow). Re-run before concluding.")
    return 0 if verdict == "PASS" else 1


def _redact(url: str) -> str:
    """Strip user:pass from a proxy URL so this script never prints a password."""
    from urllib.parse import urlparse
    u = urlparse(url)
    return f"{u.scheme}://{u.hostname}:{u.port}" if u.hostname else "<proxy>"


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[!] interrupted")
        raise SystemExit(130)
