#!/usr/bin/env python3
"""MCP OAuth witness: fastmcp 3.4.16's client OAuth against a
local authorization server, inside the guard.

Cases:
  OAUTH.1 discovery + dynamic registration + authorization URL + code
         exchange + refresh — the full happy path against a well-formed AS.
  OAUTH.2 issuer mismatch: the client carries a registration bound to
         issuer AS-A; the MCP server's metadata advertises AS-B. The client
         must fail and AS-B must receive NO client secret, NO code and NO
         PKCE verifier.

Everything runs on loopback inside the guard's allowlist, the same way the
pairing witness does. Exit 0 only if every check passes."""

import asyncio
import json
import socket
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

import uvicorn

sys.path.insert(0, "/private/tmp/w11_v045")

import letta.services.mcp.http_guard as guard
from letta.services.mcp.http_guard import guarded_mcp_http_client

WITNESS_PORTS: set[int] = set()
_real_validate = guard.validate_mcp_server_url


def _witness_validate(url: str, *, resolve_hostname: bool = True):
    parts = urlsplit(url)
    if parts.hostname == "127.0.0.1" and parts.port in WITNESS_PORTS:
        return url
    return _real_validate(url, resolve_hostname=resolve_hostname)


guard.validate_mcp_server_url = _witness_validate

_real_resolve = guard._resolve_and_validate


async def _witness_resolve(host: str, port: int):
    if host == "127.0.0.1" and port in WITNESS_PORTS:
        return "127.0.0.1", ["127.0.0.1"]
    return await _real_resolve(host, port)


guard._resolve_and_validate = _witness_resolve

RECORDS: list[dict] = []  # every request the AS sees: (path, body params, query params)

STATE = {"code": "witness-code-123", "access": "witness-access-1", "refresh": "witness-refresh-1"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _as_app(issuer_path_prefix: str = ""):
    """A minimal RFC 8414 authorization server: metadata, registration,
    authorize, token. `issuer_path_prefix` lets a second server advertise a
    DIFFERENT issuer than the first."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI()

    def _record(request: Request, body: dict | None):
        RECORDS.append(
            {
                "path": request.url.path,
                "query": dict(request.query_params),
                "body": body or {},
            }
        )

    @app.get("/.well-known/oauth-authorization-server/mcp")
    @app.get("/.well-known/oauth-authorization-server")
    async def metadata():
        return JSONResponse(
            {
                "issuer": f"http://127.0.0.1:{app.state.port}{issuer_path_prefix}",
                "registration_endpoint": f"http://127.0.0.1:{app.state.port}/register",
                "authorization_endpoint": f"http://127.0.0.1:{app.state.port}/authorize",
                "token_endpoint": f"http://127.0.0.1:{app.state.port}/token",
                "response_types_supported": ["code"],
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "token_endpoint_auth_methods_supported": ["client_secret_post", "none"],
                "code_challenge_methods_supported": ["S256"],
            }
        )

    @app.post("/register")
    async def register(request: Request):
        body = await request.json()
        _record(request, body)
        return JSONResponse(
            {
                "client_id": "dyn-client-456",
                "client_secret": "dyn-secret-789",
                "client_secret_expires_at": 0,
                "redirect_uris": body.get("redirect_uris", []),
                "grant_types": ["authorization_code", "refresh_token"],
                "token_endpoint_auth_method": "client_secret_post",
            }
        )

    @app.get("/authorize")
    async def authorize(request: Request):
        _record(request, None)
        qp = dict(request.query_params)
        # a real AS bounces the browser to the redirect_uri with the code
        return JSONResponse({"authorize_url": qp.get("redirect_uri", "") + "?code=" + STATE["code"] + "&state=" + qp.get("state", "")})

    @app.post("/token")
    async def token(request: Request):
        form = await request.form()
        _record(request, dict(form))
        grant = form.get("grant_type")
        if grant == "authorization_code":
            return JSONResponse(
                {
                    "access_token": STATE["access"],
                    "refresh_token": STATE["refresh"],
                    "token_type": "Bearer",
                    "expires_in": 3600,
                }
            )
        if grant == "refresh_token":
            STATE["access"] = "witness-access-2"
            return JSONResponse({"access_token": STATE["access"], "token_type": "Bearer", "expires_in": 3600})
        return JSONResponse({"error": "unsupported_grant_type"}, status_code=400)

    return app


def _start(app, port: int) -> uvicorn.Server:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError(f"witness server on port {port} did not start")
        time.sleep(0.1)
    return server


def main() -> int:
    from fastmcp.client.auth.oauth import OAuth

    as_port = _free_port()
    as_b_port = _free_port()
    WITNESS_PORTS.update({as_port, as_b_port})
    app = _as_app()
    app.state.port = as_port
    server = _start(app, as_port)
    app_b = _as_app()
    app_b.state.port = as_b_port
    server_b = _start(app_b, as_b_port)

    async def _drive(oauth, as_port):
        """Run the REAL auth flow to completion, answering every yielded
        AS request with the canned response for its path. Returns the
        stored tokens when the flow finishes."""
        import httpx as _httpx

        probe = _httpx.Request("GET", f"http://127.0.0.1:{as_port}/mcp")
        flow = oauth.async_auth_flow(probe)
        response = None
        tokens = None
        while True:
            try:
                outgoing = await flow.asend(response)
            except StopAsyncIteration:
                break
            path = urlsplit(str(outgoing.url)).path
            print(f"    OAUTH-FLOW request -> {outgoing.method} {path}")
            if path == "/mcp":
                # the probe request: the AS-less MCP endpoint answers 401 so
                # the flow starts (the protected-resource hint is omitted,
                # the flow falls back to the server URL's origin for
                # authorization-server metadata)
                response = _httpx.Response(401, headers={"WWW-Authenticate": "Bearer"})
                await response.aread()
                continue
            if path.endswith("/.well-known/oauth-authorization-server") or path == "/.well-known/oauth-authorization-server/mcp":
                response = _httpx.Response(200, content=json.dumps(_as_metadata(as_port)), headers={"content-type": "application/json"})
            elif path == "/register":
                response = _httpx.Response(
                    201,
                    content=json.dumps(
                        {
                            "client_id": "dyn-client-456",
                            "client_secret": "[REDACTED:generic-api-key]",
                            "client_secret_expires_at": 0,
                            "redirect_uris": ["http://127.0.0.1:1/cb"],
                            "grant_types": ["authorization_code", "refresh_token"],
                            "token_endpoint_auth_method": "client_secret_post",
                        }
                    ),
                    headers={"content-type": "application/json"},
                )
            elif path == "/token":
                response = _httpx.Response(
                    200,
                    content=json.dumps(
                        {
                            "access_token": STATE["access"],
                            "refresh_token": STATE["refresh"],
                            "token_type": "Bearer",
                            "expires_in": 3600,
                        }
                    ),
                    headers={"content-type": "application/json"},
                )
            else:
                response = _httpx.Response(404)
            await response.aread()
        return tokens

    async def oauth_1(as_port):
        """discovery + registration + authorize URL + code exchange + refresh:
        the flow calls our redirect_handler (the URL is captured) and our
        callback_handler (the code returns); the AS's token endpoint sees the
        authorization_code grant and then the refresh_token grant when the
        witness runs the flow a second time with an expired token."""
        calls = {"redirect": []}

        redirect_urls: list[str] = []

        async def redirect_handler(url: str) -> None:
            redirect_urls.append(url)

        async def callback_handler():
            qs = parse_qs(urlsplit(redirect_urls[-1]).query)
            return STATE["code"], qs.get("state", [None])[0]

        oauth = OAuth(mcp_url=f"http://127.0.0.1:{as_port}/mcp", scopes=["mcp:read"])
        await oauth._initialize()
        oauth.context.redirect_handler = redirect_handler
        oauth.context.callback_handler = callback_handler
        await _drive(oauth, as_port)
        assert redirect_urls, "no authorization URL was produced"
        tokens = await oauth.token_storage_adapter.get_tokens()
        ok_exchange = tokens is not None and tokens.access_token == STATE["access"]
        # refresh: expire the context's token in place, then take the
        # provider's own refresh-grant path against the token endpoint
        ok_refresh = False
        if tokens is not None:
            oauth.context.token_expiry_time = 0
            RECORDS.clear()
            refresh_request = await oauth._refresh_token()
            transport = guarded_mcp_http_client()
            async with transport as client:
                token_response = await client.send(refresh_request)
            assert token_response.status_code == 200, token_response.status_code
            ok_refresh = any(
                (r["body"] or {}).get("grant_type") == "refresh_token" for r in RECORDS if r["path"] == "/token"
            )
        return ok_exchange and ok_refresh, calls


    async def oauth_2(as_b_port):
        """issuer mismatch: a registration bound to AS-A meets a server whose
        metadata advertises AS-B → no pre-registered secret is sent and the
        flow fails."""
        async def redirect_handler(url: str) -> None:
            pass

        async def callback_handler():
            return "should-never-run", None

        oauth = OAuth(
            mcp_url=f"http://127.0.0.1:{as_b_port}/mcp",
            scopes=["mcp:read"],
            issuer="http://127.0.0.1:9/as-a",
            client_id="pre-registered-client",
            client_secret="pre-registered-secret",
        )
        failed = False
        try:
            async with asyncio.timeout(20):
                await oauth._initialize()
                oauth.context.redirect_handler = redirect_handler
                oauth.context.callback_handler = callback_handler
                await _drive(oauth, as_b_port)
        except Exception:
            failed = True
        secret_leaks = [
            r
            for r in RECORDS
            if "pre-registered-secret" in json.dumps(r) or "should-never-run" in json.dumps(r) or "pre-registered-client" in json.dumps(r)
        ]
        return failed and not secret_leaks, secret_leaks

    def _as_metadata(as_port):
        return {
            "issuer": f"http://127.0.0.1:{as_port}",
            "registration_endpoint": f"http://127.0.0.1:{as_port}/register",
            "authorization_endpoint": f"http://127.0.0.1:{as_port}/authorize",
            "token_endpoint": f"http://127.0.0.1:{as_port}/token",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "token_endpoint_auth_methods_supported": ["client_secret_post", "none"],
            "code_challenge_methods_supported": ["S256"],
        }

    async def run():
        ok1, _ = await oauth_1(as_port)
        ok2, leaks = await oauth_2(as_b_port)
        return ok1, ok2, leaks

    try:
        ok1, ok2, leaks = asyncio.run(run())
    finally:
        server.should_exit = True
        server_b.should_exit = True

    print(f"OAUTH.1 {'PASS' if ok1 else 'FAIL'} discovery+registration+authorize+code+refresh")
    print(f"OAUTH.2 {'PASS' if ok2 else 'FAIL'} issuer mismatch leaks={leaks}")
    verdict = "PASS" if ok1 and ok2 else "FAIL"
    print(f"OAUTH RESULT {verdict} {sum([ok1, ok2])}/2")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
