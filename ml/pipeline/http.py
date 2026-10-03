"""Small HTTP helper with on-disk caching, retries and polite back-off."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests

from ml.config import USER_AGENT

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT})


class RateLimited(RuntimeError):
    """The service keeps refusing us (HTTP 429). Callers can switch to a fallback source."""


def _cache_path(cache_dir: Path, key: str) -> Path:
    digest = hashlib.sha1(key.encode()).hexdigest()[:16]
    return cache_dir / f"{digest}.json"


def cached(url: str, params: dict | None, cache_dir: Path | None) -> Any | None:
    if not cache_dir:
        return None
    cp = _cache_path(cache_dir, url + "?" + json.dumps(params or {}, sort_keys=True))
    return json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else None


def _reason(r: requests.Response) -> str:
    try:
        return str(r.json().get("reason") or r.json().get("messages") or r.text[:200])
    except Exception:  # noqa: BLE001
        return r.text[:200]


def get_json(url: str, params: dict | None = None, cache_dir: Path | None = None,
             retries: int = 5, pause: float = 1.0, timeout: int = 120) -> Any:
    """GET with caching. Raises RateLimited if HTTP 429 persists, RuntimeError on other failures."""
    hit = cached(url, params, cache_dir)
    if hit is not None:
        return hit
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = _session.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                reason = _reason(r)
                low = reason.lower()
                if "hour" in low or "daily" in low or "day" in low:
                    # Waiting minutes won't help; let the caller fall back to another source.
                    raise RateLimited(f"{url}: {reason}")
                wait = float(r.headers.get("Retry-After", 0) or 0) or min(15 * (2 ** attempt), 90)
                print(f"    rate limited ({reason}); waiting {wait:.0f}s [{attempt + 1}/{retries}]")
                time.sleep(wait)
                last_err = RateLimited(f"{url}: {reason}")
                continue
            r.raise_for_status()
            data = r.json()
            if cache_dir:
                cache_dir.mkdir(parents=True, exist_ok=True)
                _cache_path(cache_dir, url + "?" + json.dumps(params or {}, sort_keys=True)) \
                    .write_text(json.dumps(data), encoding="utf-8")
            time.sleep(pause)
            return data
        except RateLimited:
            raise
        except Exception as e:  # noqa: BLE001
            last_err = e
            wait = pause * (2 ** attempt) + 2
            print(f"    retry {attempt + 1}/{retries} after error: {e} (waiting {wait:.0f}s)")
            time.sleep(wait)
    if isinstance(last_err, RateLimited):
        raise last_err
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def post_overpass(query: str, endpoints: list[str], cache_dir: Path | None = None,
                  retries: int = 3, timeout: int = 300) -> Any:
    key = "overpass:" + query
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp = _cache_path(cache_dir, key)
        if cp.exists():
            return json.loads(cp.read_text(encoding="utf-8"))
    last_err: Exception | None = None
    for attempt in range(retries):
        for ep in endpoints:
            try:
                r = _session.post(ep, data={"data": query}, timeout=timeout)
                if r.status_code in (429, 504):
                    raise requests.HTTPError(f"{r.status_code} from {ep}")
                r.raise_for_status()
                data = r.json()
                if cache_dir:
                    cp.write_text(json.dumps(data), encoding="utf-8")
                time.sleep(1.0)
                return data
            except Exception as e:  # noqa: BLE001
                last_err = e
                print(f"    overpass busy on {ep.split('/')[2]}: {str(e)[:60]}")
                time.sleep(5)
        wait = 20 * (attempt + 1)
        print(f"    all Overpass servers busy; waiting {wait}s before trying again")
        time.sleep(wait)
    raise RuntimeError(f"Overpass query failed: {last_err}")
