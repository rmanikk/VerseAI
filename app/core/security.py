import hmac

from fastapi import Header, HTTPException

from app.core.config import settings


def require_service_auth(authorization: str | None = Header(default=None)) -> str:
    if not settings.service_token:
        raise HTTPException(status_code=503, detail={"code": "AUTH_NOT_CONFIGURED", "message": "Service authentication is not configured."})
    supplied = authorization.removeprefix("Bearer ") if authorization else ""
    if not hmac.compare_digest(supplied, settings.service_token):
        raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED", "message": "A valid VerseServer service token is required."})
    return "verse-server"
