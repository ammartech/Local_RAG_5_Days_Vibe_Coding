"""
rate_limiter.py — In-memory per-IP rate limiter.
"""

import time
from collections import defaultdict
import config


_hits: dict[str, list[float]] = defaultdict(list)


def is_allowed(ip: str) -> bool:
    """Return True if this IP hasn't exceeded the per-minute limit."""
    now = time.time()
    window = 60.0

    # Prune old entries
    _hits[ip] = [t for t in _hits[ip] if now - t < window]

    if len(_hits[ip]) >= config.SECURITY.rate_limit_per_minute:
        return False

    _hits[ip].append(now)
    return True
