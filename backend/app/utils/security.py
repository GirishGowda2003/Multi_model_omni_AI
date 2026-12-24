from __future__ import annotations

import hashlib
import logging
import secrets

from fastapi import Depends, Header

from app.config import Settings, get_settings
from app.utils.errors import AuthenticationError

logger = logging.getLogger(__name__)


async def get_owner(
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> str:
    """Authenticate and return a stable owner id (hash of the API key; never the key itself).

    Auth is skipped only in development with no keys configured, in which case everyone is 'anonymous'.
    """
    keys = settings.api_key_list
    if not keys:
        if settings.environment == "development":
            return "anonymous"
        raise AuthenticationError("Server has no API keys configured.")
    supplied = x_api_key or ""
    # compare against every key in constant time to avoid timing leaks
    matched = [secrets.compare_digest(supplied.encode(), k.encode()) for k in keys]
    if not any(matched):
        raise AuthenticationError("Missing or invalid API key.")
    return hashlib.sha256(supplied.encode()).hexdigest()[:24]


require_api_key = get_owner  # backwards-compatible alias for router-level dependencies
