import hmac
import json

from app.core.config import settings


class BodyLimitExceeded(Exception):
    pass


class ServiceBoundaryMiddleware:
    """Reject unauthenticated API traffic and oversized bodies before multipart parsing."""

    def __init__(self, app): self.app=app

    async def __call__(self, scope, receive, send):
        if scope["type"]!="http" or not scope.get("path", "").startswith("/v1"):
            return await self.app(scope,receive,send)
        headers={k.lower():v for k,v in scope.get("headers",[])}
        def respond(status,code,message):
            body=json.dumps({"detail":{"code":code,"message":message}}).encode()
            async def send_error():
                await send({"type":"http.response.start","status":status,"headers":[(b"content-type",b"application/json"),(b"content-length",str(len(body)).encode())]})
                await send({"type":"http.response.body","body":body})
            return send_error()
        if not settings.service_token:
            return await respond(503,"AUTH_NOT_CONFIGURED","Service authentication is not configured.")
        supplied=headers.get(b"authorization",b"").decode("latin1").removeprefix("Bearer ")
        if not hmac.compare_digest(supplied,settings.service_token):
            return await respond(401,"UNAUTHORIZED","A valid VerseServer service token is required.")
        limit=settings.max_upload_bytes+1024*1024
        raw_length=headers.get(b"content-length")
        if raw_length:
            try:
                if int(raw_length)>limit: return await respond(413,"UPLOAD_TOO_LARGE","Request exceeds the configured upload limit.")
            except ValueError: return await respond(400,"INVALID_CONTENT_LENGTH","Invalid Content-Length header.")
        received=0
        async def limited_receive():
            nonlocal received
            message=await receive()
            if message["type"]=="http.request":
                received+=len(message.get("body",b""))
                if received>limit: raise BodyLimitExceeded
            return message
        response_started=False
        async def tracked_send(message):
            nonlocal response_started
            if message["type"]=="http.response.start": response_started=True
            await send(message)
        try:
            await self.app(scope,limited_receive,tracked_send)
        except BodyLimitExceeded:
            if not response_started: await respond(413,"UPLOAD_TOO_LARGE","Request exceeds the configured upload limit.")
