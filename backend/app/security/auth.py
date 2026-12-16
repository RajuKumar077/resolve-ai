"""API-key authentication. Disabled when RESOLVEAI_API_KEYS is empty (local development)."""

import hmac

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import get_settings


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Returns an actor id for audit logs. Raises 401 when keys are configured and the header is wrong."""
    keys = get_settings().api_key_list
    if not keys:
        return "anonymous"
    if api_key and any(hmac.compare_digest(api_key, key) for key in keys):
        return f"key:{api_key[-4:]}"
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key.",
                        headers={"WWW-Authenticate": "API-Key"})
