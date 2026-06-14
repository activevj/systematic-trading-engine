"""One-time daily Kite Connect authentication.

Usage:
    python scripts/kite_login.py

Flow:
  1. Reads KITE_API_KEY and KITE_API_SECRET from .env.
  2. Prints the Zerodha login URL — open it in a browser, complete login + 2FA.
  3. After the redirect to https://127.0.0.1/?request_token=... (page won't
     load — that is expected), copy the request_token from the URL and paste it
     here.
  4. Exchanges the token for an access token and writes/updates
     KITE_ACCESS_TOKEN=... in .env.

The access token expires at 6 AM the next morning (IST). Re-run this script
each trading day before running any data-loading scripts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow running from repo root or scripts/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from kiteconnect import KiteConnect

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _read_env_lines() -> list[str]:
    if ENV_PATH.exists():
        return ENV_PATH.read_text(encoding="utf-8").splitlines()
    return []


def _write_access_token(token: str) -> None:
    """Update or append KITE_ACCESS_TOKEN in .env, preserving all other lines."""
    lines = _read_env_lines()
    new_lines = [l for l in lines if not l.startswith("KITE_ACCESS_TOKEN=")]
    new_lines.append(f"KITE_ACCESS_TOKEN={token}")
    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def main() -> None:
    load_dotenv(ENV_PATH, override=True)

    api_key = os.getenv("KITE_API_KEY", "").strip()
    api_secret = os.getenv("KITE_API_SECRET", "").strip()

    if not api_key or not api_secret:
        print("ERROR: KITE_API_KEY and KITE_API_SECRET must be set in .env")
        sys.exit(1)

    kite = KiteConnect(api_key=api_key)

    login_url = kite.login_url()
    print("\n=== Kite Connect Login ===")
    print(f"\nOpen this URL in your browser and complete Zerodha login + 2FA:\n\n  {login_url}\n")
    print("After login the browser will redirect to https://127.0.0.1/?request_token=...")
    print("The page won't load — that is expected. Copy the 'request_token' value from the URL.\n")

    request_token = input("Paste request_token here: ").strip()
    if not request_token:
        print("ERROR: No request_token provided. Exiting.")
        sys.exit(1)

    try:
        session = kite.generate_session(request_token, api_secret=api_secret)
    except Exception as exc:
        print(f"ERROR: Could not generate session — {exc}")
        sys.exit(1)

    access_token: str = session["access_token"]
    _write_access_token(access_token)

    print(f"\nSuccess! Access token written to {ENV_PATH}")
    print("Note: this token expires at 6 AM IST the next morning.")
    print("Re-run this script each trading day before loading Kite data.\n")


if __name__ == "__main__":
    main()
