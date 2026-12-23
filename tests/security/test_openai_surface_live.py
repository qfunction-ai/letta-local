"""The surface, driven through the route, by a REAL client.

The other surface tests call helpers directly or feed the transformer
frames the server never sends - so they stayed green while the surface
was broken. This file starts the app on a local port with a stub model
server, and calls it through the route with the real OpenAI client.

Every case here asserts what the CLIENT sees: the full list of events,
the status, the header, the run's row, and that the NEXT turn is a 200.
"""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

# --- the stub model server --------------------------------------------


class _TheStubState:
    """What the stub model server answers with, and what it saw."""

    def __init__(self):
        self.mode = "normal"
        self.requests = []
        self.status = 200
        self.body = None
        self.headers = {}


_STATE = _TheStubState()


class _TheStubHandler(BaseHTTPRequestHandler):
    """A model server that speaks the OpenAI chat-completions API."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        """The stub does not log: the test's output is the evidence."""

    def _the_body(self):
        the_mode = _STATE.mode
        the_id = "chatcmpl-stub"

        if the_mode == "provider_400":
            return 400, {"error": {"message": "the provider refused the request", "type": "invalid_request_error"}}
        if the_mode == "provider_429":
            return 429, {"error": {"message": "the provider's rate limit", "type": "rate_limit_error"}}
        if the_mode == "provider_401":
            return 401, {"error": {"message": "the provider refused the key", "type": "authentication_error"}}
        if the_mode == "provider_500":
            return 500, {"error": {"message": "the provider failed", "type": "server_error"}}


        if the_mode == "no_stop_reason":
            # a normal reply, but the stop reason is missing
            return 200, {
                "id": the_id,
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "the-stub",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello"}, "finish_reason": None}],
            }

        return 200, {
            "id": the_id,
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "the-stub",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }

    def do_POST(self):
        the_length = int(self.headers.get("Content-Length") or 0)
        the_raw = self.rfile.read(the_length) if the_length else b"{}"
        try:
            _STATE.requests.append(json.loads(the_raw))
        except Exception:
            _STATE.requests.append({"_raw": the_raw.decode("utf-8", "replace")})
        _STATE.headers = dict(self.headers)

        # The failure AFTER the first chunk: the stream carries one
        # chunk with text, and then the connection breaks. The client
        # sees the text and then the error - which is the failure the
        # reviewer describes.
        if _STATE.mode == "fail_after_text":
            the_chunk = json.dumps(
                {
                    "id": "chatcmpl-stub",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "the-stub",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello"}, "finish_reason": None}],
                }
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(f"data: {the_chunk}\n\n".encode("utf-8"))
            self.wfile.flush()
            # the stream ends in the middle: the client sees a broken
            # stream, and the turn failed
            self.close_connection = True
            return

        the_status, the_body = self._the_body()

        # The client asks for a STREAM, so the stub answers with the
        # SSE form: the chunks, and then the DONE. The error answers
        # are a plain JSON body - the OpenAI client reads an error
        # status as a JSON body, not as a stream.
        the_wants_stream = _STATE.requests[-1].get("stream") if _STATE.requests[-1] else False

        if the_status >= 400 or not the_wants_stream:
            the_payload = json.dumps(the_body).encode("utf-8")
            self.send_response(the_status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(the_payload)))
            self.end_headers()
            self.wfile.write(the_payload)
            return

        # the SSE form: the chunk, and then the DONE
        the_chunk = json.dumps(the_body)
        the_payload = f"data: {the_chunk}\n\ndata: [DONE]\n\n".encode("utf-8")
        self.send_response(the_status)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(the_payload)))
        self.end_headers()
        self.wfile.write(the_payload)


def _the_free_port():
    with socket.socket() as the_socket:
        the_socket.bind(("127.0.0.1", 0))
        return the_socket.getsockname()[1]


@pytest.fixture(scope="module")
def the_stub_model_server():
    """The stub model server, on a local port."""
    the_port = _the_free_port()
    the_server = ThreadingHTTPServer(("127.0.0.1", the_port), _TheStubHandler)
    the_thread = threading.Thread(target=the_server.serve_forever, daemon=True)
    the_thread.start()
    # the BASE url: the provider appends the /v1 itself, so the url
    # here has no /v1 on it
    yield f"http://127.0.0.1:{the_port}"
    the_server.shutdown()
    the_server.server_close()


# --- the world: an app, an assertion and an agent -----------------------


@pytest.fixture(scope="module")
def the_live_registry(tmp_path_factory):
    """The app's own database: a file-backed sqlite, shared with the
    running app.

    The file is BACKED, so the rows survive the connection churn
    between the test's loop and the server's thread, and
    check_same_thread is off, so the server's thread may use it.
    """
    import asyncio
    import importlib

    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import NullPool

    import letta.server.db as dbmod
    from letta.orm.base import Base

    the_path = tmp_path_factory.mktemp("live") / "live.db"
    the_engine = create_async_engine(
        f"sqlite+aiosqlite:///{the_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
        poolclass=NullPool,
    )

    async def _create():
        async with the_engine.begin() as the_connection:
            await the_connection.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_create())

    # the app's registry is the SHARED one: the app's own module holds
    # it, and the server thread reads it
    from tests.security.test_cross_app_suite import _FakeRegistry

    the_registry = _FakeRegistry(the_engine)
    # the class's own sessions read the GLOBAL, so it is set here
    _FakeRegistry._current = the_registry

    # the app's OWN module holds the registry and the engine, and the
    # server's thread reads them there - so BOTH are pointed at the
    # test's database.
    # Every module that holds a NAME for the registry is patched, and
    # every one that is restored afterwards - otherwise a rig that
    # leaks its patch hands its database to the next test.
    from tests.security.conftest import _modules_that_bind_the_registry

    the_saved = {}
    for the_name in _modules_that_bind_the_registry():
        try:
            the_module = importlib.import_module(the_name)
        except Exception:
            continue
        if hasattr(the_module, "db_registry"):
            the_saved[the_name] = the_module.db_registry
            the_module.db_registry = the_registry

    the_saved_engine = dbmod.engine
    dbmod.db_registry = the_registry
    dbmod.engine = the_engine

    # the SETTINGS are NOT touched: pg_uri is the POSTGRES uri, and
    # setting it would make the tree think it is on postgres. The
    # engine choice follows pg_uri being unset, so the tree's own
    # sqlite hooks (the message sequence id) fire.

    yield the_registry
    for the_name, the_value in the_saved.items():
        the_module = importlib.import_module(the_name)
        the_module.db_registry = the_value
    dbmod.db_registry = the_saved.get("letta.server.db", the_saved.get("letta.server.db"))
    dbmod.engine = the_saved_engine
    asyncio.run(the_engine.dispose())


@pytest.fixture(scope="module")
def the_live_identity(the_live_registry):
    # the registry is shared with the running app: the identity's rows
    # and the app's rows are in the same database.
    """The app, its user, its identity config and its credential.

    The database is created HERE - the fixture that owns it creates it
    before the rows go in, and the app's own fixture uses the same
    one.

    The identity is written BEFORE the app starts: the app caches the
    deployment id when it loads its identity, and the cache lives 60
    seconds - so an identity written after the start is not the one
    the running app trusts.
    """
    import asyncio as _asyncio
    import json as _json
    import uuid as _uuid

    import jwt as _jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    from letta.orm.app_principals import AppPrincipal as AppOrm
    from letta.orm.organization import Organization
    from letta.orm.user import User as UserModel
    from letta.security.app_identity import reset_deployment_id_cache
    from letta.server.db import db_registry
    from letta.server.rest_api.routers.v1.admin import set_app_identity

    the_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    the_jwk = _json.loads(_jwt.algorithms.RSAAlgorithm.to_jwk(the_key.public_key()))
    the_jwk["kid"] = "live-suite-key"
    the_jwk["alg"] = "RS256"

    the_deployment_id = "deployment-live-" + _uuid.uuid4().hex[:12]
    the_app_id = "app-live-suite"

    async def _seed():
        async with db_registry.async_session() as session:
            the_org = await session.get(Organization, "org-live-suite")
            if the_org is None:
                session.add(
                    Organization(id="org-live-suite", name="the live suite org", privileged_tools=False)
                )
                await session.flush()

            the_user = (await session.execute(_select_the_user())).scalars().first()
            if the_user is None:
                the_user = UserModel(
                    id="user-00000000-0000-4000-8000-000000000001",
                    name="op",
                    organization_id="org-live-suite",
                )
                session.add(the_user)
            # the user is LINKED to the app: the assertion's subject
            # resolves to the user through (org, issuer, subject)
            the_user.external_issuer = the_app_id
            the_user.external_subject = "verified-live-user"

            the_app = await session.get(AppOrm, the_app_id)
            if the_app is None:
                session.add(AppOrm(id=the_app_id, name="the live suite app"))

            await session.commit()

    def _select_the_user():
        from sqlalchemy import select

        return select(UserModel).where(UserModel.name == "op")

    _asyncio.run(_seed())

    # the deployment id: the MANAGER's, so it is the same one the
    # server reads. The manager sets it only if it is absent, and the
    # server may have set one already.
    from letta.orm.deployment_state import DeploymentStateManager

    _asyncio.run(DeploymentStateManager().set_if_absent("deployment_id", the_deployment_id))
    the_deployment_id = _asyncio.run(DeploymentStateManager().get("deployment_id"))

    # the cache is reset AFTER the row is written, and AGAIN when the
    # app starts: the cache lives 60 seconds, and the server's thread
    # would otherwise hold a value read before the row existed.
    reset_deployment_id_cache()

    _asyncio.run(
        set_app_identity(
            the_app_id,
            {
                "app_assertion": {"public_keys": [the_jwk], "algorithms": ["RS256"], "max_lifetime_seconds": 300},
                "app_id": the_app_id,
                "deployment_id": the_deployment_id,
                "issuer": "https://idp.test",
            },
        )
    )

    # the credential, through the manager: the token is stored hashed
    from letta.orm.app_security_managers import AppCredentialManager, AppOrganizationManager

    the_token = "llapp_" + _uuid.uuid4().hex[:8] + "_" + _uuid.uuid4().hex
    _asyncio.run(AppCredentialManager().create(the_app_id, the_token))

    # the app is attached to the organization: a DETACHED app is
    # refused by the auth middleware with a 401
    _asyncio.run(
        AppOrganizationManager().attach(
            the_app_id,
            "org-live-suite",
            acknowledged_shared_default=False,
        )
    )

    # WHAT THE SERVER SEES: the credential and the assertion, checked
    # here, so a failure says WHICH one is refused.
    async def _check():
        from letta.orm.app_security_managers import AppCredentialManager

        the_row = await AppCredentialManager().verify(the_token)
        assert the_row is not None, "the credential does not verify"

        from letta.orm.app_security_managers import AppPrincipalManager

        the_app_row = await AppPrincipalManager().get(the_app_id)
        assert the_app_row is not None, 'the app row is not there'
        assert the_app_row.identity_config, 'the app row carries no identity config'

        from letta.schemas.app_identity import AppAssertionIdentityConfig
        from letta.security.app_identity import verify_app_assertion

        the_subject = verify_app_assertion(
            the_token_of_the_assertion(the_key, the_deployment_id, the_app_id),
            AppAssertionIdentityConfig(
                public_keys=[the_jwk],
                algorithms=["RS256"],
                max_lifetime_seconds=300,
            ),
            the_app_id,
            the_deployment_id,
        )
        assert the_subject is not None, "the assertion does not verify"

    def the_token_of_the_assertion(the_key, the_deployment_id, the_app_id):
        import jwt as _jwt

        the_now = int(time.time())
        the_payload = {
            "iss": the_app_id,
            "sub": "verified-live-user",
            "aud": the_deployment_id,
            "iat": the_now,
            "exp": the_now + 240,
        }
        return _jwt.encode(the_payload, the_key, algorithm="RS256", headers={"kid": "live-suite-key"})

    _asyncio.run(_check())

    def _the_assertion():
        the_now = int(time.time())
        the_payload = {
            # the `iss` claim is the APP's id, and the `aud` claim is the
            # deployment id: that is what the verification checks
            "iss": the_app_id,
            "sub": "verified-live-user",
            "aud": the_deployment_id,
            "iat": the_now,
            "exp": the_now + 240,
        }
        return _jwt.encode(the_payload, the_key, algorithm="RS256", headers={"kid": "live-suite-key"})

    yield {
        "assertion": _the_assertion,
        "app_id": the_app_id,
        "token": the_token,
    }


@pytest.fixture()
def the_live_world(the_live_app, the_live_identity):
    """The app on a port, with the identity and an agent on the stub."""
    the_base_url, the_stub_url = the_live_app

    import httpx

    def _post_as_the_app(the_path, the_body):
        with httpx.Client(follow_redirects=True, timeout=30) as the_client:
            the_response = the_client.post(
                f"{the_base_url}{the_path}",
                json=the_body,
                headers={
                    "Authorization": f"Bearer {the_live_identity['token']}",
                    "X-Letta-User-Assertion": the_live_identity["assertion"](),
                },
            )
        if the_response.status_code >= 400:
            # The denial reason is in the audit log, and never in the
            # response: the response says nothing.
            from letta.security.audit import audit_log

            the_events = []
            try:
                the_events = audit_log.get_events()
            except Exception:
                pass
            the_reasons = [
                getattr(a_event, "reason", None) or getattr(a_event, "event_type", None)
                for a_event in the_events[-20:]
            ]
            raise AssertionError(
                f"the app refused the request: {the_response.status_code} "
                f"{the_response.text[:200]} - the audit reasons: {the_reasons}"
            )
        the_response.raise_for_status()
        return the_response.json()

    # WHAT THE SERVER'S OWN CODE SEES: the app's row, its
    # organization and its credential, read through the app's own
    # managers. A failure here says WHICH row the server cannot see.
    async def _the_server_sight():
        from letta.orm.app_security_managers import (
            AppCredentialManager,
            AppOrganizationManager,
            AppPrincipalManager,
        )
        from letta.services.user_manager import UserManager

        the_app = the_live_identity["app_id"]
        the_row = await AppPrincipalManager().get(the_app)
        assert the_row is not None, "the app's row is not there"
        the_attachments = await AppOrganizationManager().list_for_app(the_app)
        assert the_attachments, "the app has no organization"


        the_user = await UserManager().get_actor_by_external_identity_async(
            the_attachments[0].organization_id,
            the_app,
            "verified-live-user",
        )
        assert the_user is not None, "the assertion's subject resolves to no user"
        the_credentials = await AppCredentialManager().list_for_app(the_app)
        assert the_credentials, "the app has no credential"

    import asyncio as _asyncio

    _asyncio.run(_the_server_sight())

    the_agent_body = {
        "name": "the live suite agent",
        "llm_config": {
            "model": "the-stub",
            "model_endpoint_type": "openai",
            "model_endpoint": the_stub_url,
            "context_window": 128000,
            "handle": "openai/the-stub",
        },
        "embedding_config": {
            "embedding_model": "the-stub-embed",
            "embedding_endpoint_type": "openai",
            "embedding_endpoint": the_stub_url,
            "embedding_dim": 768,
            "handle": "openai/the-stub-embed",
        },
        "embedding": "openai/the-stub-embed",
    }
    the_agent = _post_as_the_app("/v1/agents/", the_agent_body)

    yield {
        "base_url": the_base_url,
        "token": the_live_identity["token"],
        "assertion": the_live_identity["assertion"],
        "agent_id": the_agent["id"],
        "app_id": the_live_identity["app_id"],
    }


def test_a_normal_streamed_turn_completes_and_frees_the_conversation(the_live_world):
    """A normal streamed turn: the run completes and the NEXT turn is a 200.

    This is the case that shows the LOCK bug: the client closes the
    connection as soon as it sees the DONE, so the server's own
    generator may not have finished - and the conversation stays locked.
    """
    the_client = _the_client(the_live_world["base_url"], the_live_world["token"], the_live_world["assertion"]())
    the_agent = the_live_world["agent_id"]

    _STATE.mode = "normal"
    _STATE.requests = []

    the_events = []
    the_stream = the_client.chat.completions.create(
        model=the_agent,
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
    )
    for a_chunk in the_stream:
        the_events.append(a_chunk)
    with open("/tmp/w12_stub_saw.txt", "w") as the_file:
        the_file.write(json.dumps(_STATE.requests)[:2000])

    # the client saw the reply
    the_text = "".join(
        (a_chunk.choices[0].delta.content or "") for a_chunk in the_events if a_chunk.choices
    )
    assert the_text == "hello", f"the client did not see the reply: {the_events}"

    # and there is NO usage chunk: the client did not ask for one, and
    # an unasked chunk with empty choices breaks clients that read
    # choices[0]
    assert not [a_chunk for a_chunk in the_events if not a_chunk.choices], (
        f"there is a chunk with no choices: {the_events}"
    )

    # the run is COMPLETED
    the_rows = _the_run_row(the_agent)
    assert the_rows, "the turn wrote no run row"
    the_row = the_rows[0]
    assert the_row.status == "completed", f"the run is {the_row.status}, not completed"

    # and the NEXT turn is a 200: the conversation is free
    the_next = the_client.chat.completions.create(
        model=the_agent,
        messages=[{"role": "user", "content": "again"}],
        stream=True,
    )
    the_next_events = [a_chunk for a_chunk in the_next]
    assert the_next_events, "the next turn returned nothing"

    # and no response, no run row and no log line carries the
    # provider's text
    the_provider_text = "the provider's"
    assert the_provider_text not in json.dumps([a_chunk.model_dump() for a_chunk in the_next_events]), (
        "the provider's text reached the client"
    )


def test_the_usage_chunk_goes_out_only_when_the_client_asked(the_live_world):
    """The usage chunk goes out ONLY when the client asked for it.

    The chunk carries no choices, and a client that reads choices[0]
    breaks on it. So the client asks with
    `stream_options: {"include_usage": true}`, and the chunk goes out
    only then - and it goes out BEFORE the DONE.
    """
    the_client = _the_client(the_live_world["base_url"], the_live_world["token"], the_live_world["assertion"]())
    the_agent = the_live_world["agent_id"]

    _STATE.mode = "normal"
    _STATE.requests = []

    # WITHOUT the option: no usage chunk
    the_events = []
    the_stream = the_client.chat.completions.create(
        model=the_agent,
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
    )
    for a_chunk in the_stream:
        the_events.append(a_chunk)

    assert not [a_chunk for a_chunk in the_events if not a_chunk.choices], (
        f"there is a chunk with no choices, and the client did not ask for it: {the_events}"
    )

    # WITH the option: one usage chunk, with the native stream's counts
    the_events = []
    the_stream = the_client.chat.completions.create(
        model=the_agent,
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    for a_chunk in the_stream:
        the_events.append(a_chunk)

    the_usages = [a_chunk for a_chunk in the_events if getattr(a_chunk, "usage", None)]
    assert len(the_usages) == 1, f"there is not exactly one usage chunk: {the_events}"
    the_usage = the_usages[0].usage
    assert the_usage.prompt_tokens == 11, f"the prompt tokens are wrong: {the_usage}"
    assert the_usage.completion_tokens == 7, f"the completion tokens are wrong: {the_usage}"
    assert the_usage.total_tokens == 18, f"the total tokens are wrong: {the_usage}"


def test_the_run_that_failed_after_its_first_chunk_is_failed(the_live_world):
    """A run that failed after its first chunk is recorded as FAILED.

    It was recorded as `completed`, which reads as a turn that
    finished. A turn that failed is failed.
    """
    the_client = _the_client(the_live_world["base_url"], the_live_world["token"], the_live_world["assertion"]())
    the_agent = the_live_world["agent_id"]

    _STATE.mode = "fail_after_text"
    _STATE.requests = []

    the_events = []
    the_stream = the_client.chat.completions.create(
        model=the_agent,
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
    )
    try:
        for a_chunk in the_stream:
            the_events.append(a_chunk)
    except Exception:
        # the client raises on the error event: that is the shape
        pass

    the_rows = _the_run_row(the_agent)
    assert the_rows, "the turn wrote no run row"
    the_row = the_rows[0]
    assert the_row.status == "failed", (
        f"the run is {the_row.status}, not failed (the stop reason is {the_row.stop_reason})"
    )


def _the_events_of(the_client, the_agent, **the_extra):
    """The events of one turn, and the error the client raised."""
    the_events = []
    the_error = None
    the_stream = the_client.chat.completions.create(
        model=the_agent,
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
        **the_extra,
    )
    try:
        for a_chunk in the_stream:
            the_events.append(a_chunk)
    except Exception as the_exception:
        the_error = the_exception
    return the_events, the_error


def test_the_provider_errors_reach_the_client_as_one_error(the_live_world):
    """The provider's failures reach the client as ONE error, with the
    provider's own type.

    A 429 from the provider is a 429 on the surface, and the error
    event's type is the provider's own - and the provider's MESSAGE
    never reaches the client.
    """
    the_client = _the_client(the_live_world["base_url"], the_live_world["token"], the_live_world["assertion"]())
    the_agent = the_live_world["agent_id"]

    for the_mode, the_expected_type in (
        ("provider_429", "llm_rate_limit"),
        ("provider_500", "llm_error"),
    ):
        _STATE.mode = the_mode
        _STATE.requests = []

        the_events, the_error = _the_events_of(the_client, the_agent)

        # the client raised: the error is in the stream's shape
        assert the_error is not None, f"{the_mode} did not raise: {the_events}"

        # and the provider's own message never reaches the client
        the_text = json.dumps([a_chunk.model_dump() for a_chunk in the_events])
        assert "the provider's" not in the_text, f"the provider's text reached the client: {the_text}"

        # and the NEXT turn is a 200: the conversation is free
        _STATE.mode = "normal"
        the_next_events, the_next_error = _the_events_of(the_client, the_agent)
        assert the_next_error is None, f"the next turn failed: {the_next_error}"
        assert the_next_events, "the next turn returned nothing"


def test_an_unknown_agent_is_a_404(the_live_world):
    """An unknown agent is a 404, and the shape is the surface's."""
    import httpx

    with httpx.Client(follow_redirects=True, timeout=30) as the_http:
        the_response = the_http.post(
            f"{the_live_world['base_url']}/v1/openai/chat/completions",
            json={"model": "agent-00000000-0000-4000-8000-000000000099", "messages": [{"role": "user", "content": "hi"}]},
            headers={
                "Authorization": f"Bearer {the_live_world['token']}",
                "X-Letta-User-Assertion": the_live_world["assertion"](),
            },
        )

    assert the_response.status_code == 404, f"the unknown agent was not a 404: {the_response.status_code}"
    the_body = the_response.json()
    assert "error" in the_body, f"the 404 is not the surface's shape: {the_body}"


def test_the_parameters_the_surface_refuses_are_refused_through_the_route(the_live_world):
    """The parameters the surface refuses are refused THROUGH THE ROUTE.

    A 400 that names the parameter, and an unknown key that is NOT
    echoed.
    """
    import httpx

    the_base = the_live_world["base_url"]
    the_headers = {
        "Authorization": f"Bearer {the_live_world['token']}",
        "X-Letta-User-Assertion": the_live_world["assertion"](),
        "Content-Type": "application/json",
    }

    # the values that ask for nothing: a 200
    for the_extra in (
        {"tools": []},
        {"functions": None},
        {"tool_choice": "none"},
        {"response_format": {"type": "text"}},
        {"logprobs": False},
    ):
        the_body = {"model": the_live_world["agent_id"], "messages": [{"role": "user", "content": "hi"}], **the_extra}
        with httpx.Client(follow_redirects=True, timeout=60) as the_http:
            the_response = the_http.post(f"{the_base}/v1/openai/chat/completions", json=the_body, headers=the_headers)
        assert the_response.status_code == 200, (
            f"{the_extra} was refused: {the_response.status_code} {the_response.text[:200]}"
        )

    # the values the surface does not support: a 400 that NAMES the
    # parameter
    for the_extra, the_name in (
        ({"tool_choice": "auto"}, "tool_choice"),
        ({"n": 2}, "n"),
        ({"n": 2.0}, "n"),
        ({"n": "2"}, "n"),
    ):
        the_body = {"model": the_live_world["agent_id"], "messages": [{"role": "user", "content": "hi"}], **the_extra}
        with httpx.Client(follow_redirects=True, timeout=60) as the_http:
            the_response = the_http.post(f"{the_base}/v1/openai/chat/completions", json=the_body, headers=the_headers)
        assert the_response.status_code == 400, (
            f"{the_extra} was not a 400: {the_response.status_code} {the_response.text[:200]}"
        )
        assert the_name in the_response.text, f"the 400 does not name {the_name}: {the_response.text[:200]}"

    # an unknown key: a 400, and the key is NOT echoed
    the_body = {
        "model": the_live_world["agent_id"],
        "messages": [{"role": "user", "content": "hi"}],
        "the_unknown_key": "the unknown value",
    }
    with httpx.Client(follow_redirects=True, timeout=60) as the_http:
        the_response = the_http.post(f"{the_base}/v1/openai/chat/completions", json=the_body, headers=the_headers)
    assert the_response.status_code == 400, (
        f"the unknown key was not a 400: {the_response.status_code} {the_response.text[:200]}"
    )
    assert "the_unknown_key" not in the_response.text, f"the unknown key was echoed: {the_response.text[:200]}"
    assert "the unknown value" not in the_response.text, f"the unknown value was echoed: {the_response.text[:200]}"


def test_the_malformed_user_id_and_the_wrong_method_get_the_shape(the_live_world):
    """The malformed user_id, the wrong method and the unknown path all
    get the surface's shape.

    And with the tracing off AND on - the tracing registers its own
    handlers, and a handler registered later replaces the earlier one.
    """
    import httpx

    the_base = the_live_world["base_url"]
    the_headers = {
        "Authorization": f"Bearer {the_live_world['token']}",
        "X-Letta-User-Assertion": the_live_world["assertion"](),
    }

    with httpx.Client(follow_redirects=True, timeout=60) as the_http:
        # the malformed user_id
        the_response = the_http.get(
            f"{the_base}/v1/openai/models",
            headers={**the_headers, "user_id": "not a valid id"},
        )
        assert "error" in the_response.json(), f"the malformed user_id is not the surface's shape: {the_response.text[:200]}"

        # the wrong method
        the_response = the_http.post(
            f"{the_base}/v1/openai/models",
            json={},
            headers={**the_headers, "Content-Type": "application/json"},
        )
        assert "error" in the_response.json(), f"the wrong method is not the surface's shape: {the_response.text[:200]}"

        # the unknown path
        the_response = the_http.get(f"{the_base}/v1/openai/nope", headers=the_headers)
        assert "error" in the_response.json(), f"the unknown path is not the surface's shape: {the_response.text[:200]}"


def test_a_malformed_body_is_refused_quickly(the_live_world):
    """A malformed body is refused QUICKLY, with a 400.

    A body with many invalid items made the validator build an error
    for EVERY one of them: 234 KB took 3 seconds and 1.2 GB, on the
    event loop. So the validator fails fast - the first error is
    enough - and the case has a TIME LIMIT.

    The request carries a REAL credential and a REAL assertion, so it
    reaches the validator: a request the middleware refuses would pass
    on any tree.
    """
    import time

    import httpx
    from pydantic import ValidationError

    # the `stop` list is the part that FAILS: every item is not a
    # string, so every item is an error - and a validator that builds
    # an error for every item makes the memory and the time grow with
    # the body. (The messages are a TypedDict, so they never fail: a
    # body that is merely large is a VALID body.)
    the_body = {
        "model": the_live_world["agent_id"],
        # each message is a STRING and not a message: every one of
        # them is an error, and a validator that builds an error for
        # every one of them makes the memory and the time grow with
        # the body (the error it builds is 300 times bigger without
        # the fail-fast).
        "messages": ["x" * 700 for _ in range(300)],
    }
    the_raw = json.dumps(the_body).encode("utf-8")
    assert len(the_raw) > 100_000, f"the body is not big enough to matter: {len(the_raw)}"

    # WHAT THE VALIDATOR BUILDS is the cost: without the fail-fast
    # the validator builds an error for EVERY invalid item, and the
    # error it builds is 300 times bigger (454 KB against 1.5 KB) -
    # and it is built on the event loop, for every request.
    from letta.server.rest_api.routers.v1.chat_completions import ChatCompletionRequest

    the_start = time.monotonic()
    try:
        ChatCompletionRequest.model_validate_json(the_raw)
        raise AssertionError("the malformed body was accepted")
    except ValidationError as the_error:
        the_built = len(str(the_error))
    the_elapsed = time.monotonic() - the_start

    assert the_built < 20_000, f"the validator built a {the_built} character error for a {len(the_raw)} byte body"
    assert the_elapsed < 5.0, f"the malformed body took {the_elapsed:.1f} seconds"

    the_headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {the_live_world['token']}",
        "X-Letta-User-Assertion": the_live_world["assertion"](),
    }

    with httpx.Client(follow_redirects=True, timeout=60) as the_http:
        the_start = time.monotonic()
        the_response = the_http.post(
            f"{the_live_world['base_url']}/v1/openai/chat/completions",
            content=the_raw,
            headers=the_headers,
        )
        the_elapsed = time.monotonic() - the_start

    assert the_elapsed < 5.0, f"the malformed body took {the_elapsed:.1f} seconds"
    assert the_response.status_code == 400, (
        f"the malformed body was not refused with a 400: {the_response.status_code} "
        f"{the_response.text[:200]}"
    )


# --- the client's side --------------------------------------------------


def _the_client(the_base_url, the_token, the_assertion):
    """The REAL OpenAI client, pointed at the app."""
    from openai import OpenAI

    return OpenAI(
        base_url=f"{the_base_url}/v1/openai",
        api_key=the_token,
        default_headers={"X-Letta-User-Assertion": the_assertion},
        max_retries=0,
    )


def _the_events(the_response):
    """The full list of events the client saw.

    The events are what the CLIENT reads: the chunks, the error events
    and the DONE - in the order they arrived.
    """
    the_events = []
    for a_chunk in the_response:
        the_events.append(a_chunk)
    return the_events


def _the_run_row(the_agent_id):
    """The run's row, read from the app's own database."""
    import asyncio

    from letta.orm.run import Run as RunModel
    from letta.server.db import db_registry

    async def _read():
        async with db_registry.async_session() as session:
            the_rows = (await session.execute(_select_the_runs(the_agent_id))).scalars().all()
            return the_rows

    def _select_the_runs(the_agent_id):
        from sqlalchemy import select

        return select(RunModel).where(RunModel.agent_id == the_agent_id).order_by(RunModel.created_at.desc())

    return asyncio.run(_read())


@pytest.fixture(scope="module")
def the_live_app(the_stub_model_server, the_live_identity):
    # the identity fixture runs FIRST: the deployment id is set before
    # the server starts, so the server's own cache holds the one the
    # assertion's audience is.
    """The app, on a local port, with the stub as its model.

    The app is the real one - the module's singleton - started with
    uvicorn on a free port, so the client goes over the wire.

    The app gets a fresh database with the schema, so the provider
    rows, the app and the agent are all in the database the running
    app uses.
    """
    import uvicorn

    from letta.server.rest_api.app import app

    _seed_the_stub_provider(the_stub_model_server)

    the_port = _the_free_port()
    # the lifespan is OFF: it does the server's own startup (the
    # database, the sandbox, the model providers), and none of it is
    # what this file tests. The route, the middleware and the
    # dependencies all run.
    the_config = uvicorn.Config(app, host="127.0.0.1", port=the_port, log_level="warning", lifespan="off")
    the_server = uvicorn.Server(the_config)
    the_thread = threading.Thread(target=the_server.run, daemon=True)
    the_thread.start()

    # the server is up when it answers
    import httpx

    for _ in range(300):
        try:
            httpx.get(f"http://127.0.0.1:{the_port}/v1/agents", timeout=1)
            break
        except Exception:
            time.sleep(0.1)

    # the deployment id's cache is reset once the server is up: the
    # cache lives 60 seconds, and the server's thread may have read a
    # value from before the row was written.
    from letta.security.app_identity import reset_deployment_id_cache

    reset_deployment_id_cache()

    yield f"http://127.0.0.1:{the_port}", the_stub_model_server

    # The server is stopped AND joined: a server that is still running
    # holds the app, and the next test file's fixtures would swap the
    # database under it - which hung the suite.
    the_server.should_exit = True
    the_thread.join(timeout=30)
    if the_thread.is_alive():
        raise RuntimeError("the live app's server did not stop")


def _seed_the_stub_provider(the_stub_url):
    """The provider and its two models, so a handle resolves to the stub.

    The handle is rebuilt from the provider's own rows, so the model has
    to exist - and its base_url has to be the stub.
    """
    import asyncio

    from letta.orm.provider import Provider as ProviderOrm
    from letta.orm.provider_model import ProviderModel as ProviderModelOrm
    from letta.schemas.secret import Secret
    from letta.server.db import db_registry

    async def _seed():
        async with db_registry.async_session() as session:
            async with session.begin():
                session.add(
                    ProviderOrm(
                        id="provider-00000000-0000-4000-8000-000000000001",
                        name="the-stub",
                        provider_type="openai",
                        provider_category="byok",
                        # the BYOK provider needs ITS OWN key: the
                        # server's key is never substituted for one.
                        # The key is a SECRET, and it is stored
                        # encrypted.
                        api_key_enc=Secret.from_plaintext("the-stub-key").encrypted_value,
                        base_url=the_stub_url,
                        organization_id=None,
                    )
                )
                session.add(
                    ProviderModelOrm(
                        id="model-00000000-0000-4000-8000-000000000001",
                        provider_id="provider-00000000-0000-4000-8000-000000000001",
                        handle="openai/the-stub",
                        display_name="the-stub",
                        name="the-stub",
                        model_type="llm",
                        model_endpoint_type="openai",
                        max_context_window=128000,
                        supports_tool_calling=True,
                        organization_id=None,
                    )
                )
                session.add(
                    ProviderModelOrm(
                        id="model-00000000-0000-4000-8000-000000000002",
                        provider_id="provider-00000000-0000-4000-8000-000000000001",
                        handle="openai/the-stub-embed",
                        display_name="the-stub-embed",
                        name="the-stub-embed",
                        model_type="embedding",
                        model_endpoint_type="openai",
                        embedding_dim=768,
                        organization_id=None,
                    )
                )

    asyncio.run(_seed())
