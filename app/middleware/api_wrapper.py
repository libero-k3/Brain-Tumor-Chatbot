import json
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response, JSONResponse


class APIWrapperMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        # ✅ Skip OpenAPI/Swagger endpoints (must NOT be wrapped)
        path = request.url.path
        if path in ("/openapi.json", "/docs", "/redoc", "/docs/oauth2-redirect", "/favicon.ico"):
            return await call_next(request)

        resp: Response = await call_next(request)

        # Pass through non-JSON
        ctype = resp.headers.get("content-type", "")
        if "application/json" not in ctype:
            return resp

        # Prevent double wrapping
        if resp.headers.get("X-API-WRAPPED") == "1":
            return resp

        # Read full body from iterator
        body = b""
        async for chunk in resp.body_iterator:
            body += chunk

        # If body is empty, still wrap consistently
        if not body:
            payload = None
        else:
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception:
                # If can't parse JSON, return original response
                return Response(
                    content=body,
                    status_code=resp.status_code,
                    headers=dict(resp.headers),
                    media_type=resp.media_type,
                )

        wrapped = {
            "statusCode": resp.status_code,
            "success": 200 <= resp.status_code < 400,
            "message": payload.get("message", "OK") if isinstance(payload, dict) else "OK",
            "data": payload,
            "errors": None,
        }

        # Preserve original headers (except content-length which will be recalculated)
        new_headers = dict(resp.headers)
        new_headers.pop("content-length", None)
        new_headers["X-API-WRAPPED"] = "1"

        return JSONResponse(wrapped, status_code=resp.status_code, headers=new_headers)
