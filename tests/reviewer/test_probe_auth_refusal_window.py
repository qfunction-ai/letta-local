"""L7: the probe remembers an auth-refused result for 5 minutes.

A 401/403 probe used to return _AUTH_UNAVAILABLE, which probe()/
probe_async() never cached — so every request re-sent the unauthenticated
POST and re-logged a WARNING. Now the cache records a deadline
(monotonic() + 300 s) for the key: within the window probe()/
probe_async() return False with no request and no log; the WARNING
appears once per window and says the next probe is in 300 s; a real
True/False result clears the deadline; reset() clears it. 407, 429, 5xx
and connection errors stay out of scope (accepted for .44).
"""

import pytest

from letta.llm_api import tool_capability_probe as tcp
from letta.llm_api.tool_capability_probe import LLMConfig, ToolCapabilityCache


def _config():
    return LLMConfig(
        model="m",
        model_endpoint_type="openai",
        model_endpoint="http://gw:8000/v1",
        context_window=8192,
        handle="openai/m",
    )


class _FakeResponse:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


@pytest.fixture()
def fresh_cache():
    cache = ToolCapabilityCache()
    cache._cache.clear()
    cache._probing.clear()
    return cache


def _clock(monkeypatch, now_holder):
    def monotonic():
        return now_holder["t"]

    monkeypatch.setattr(tcp.time, "monotonic", monotonic)


def _stub_401(monkeypatch, counter):
    def post(url, json=None, headers=None, timeout=None, **kwargs):
        counter["requests"] += 1
        return _FakeResponse(401, text="unauthorized")

    monkeypatch.setattr(tcp.requests, "post", post)


# --- (a) sync: 401 at t=0 and t=10 -> one request, one WARNING, both False ---


def test_sync_401_probes_once_per_window(fresh_cache, monkeypatch):
    now = {"t": 0.0}
    _clock(monkeypatch, now)
    counter = {"requests": 0}
    _stub_401(monkeypatch, counter)

    warnings = []
    monkeypatch.setattr(tcp.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    cfg = _config()
    assert fresh_cache.probe(cfg) is False
    assert now["t"] < 300  # inside the window
    assert fresh_cache.probe(cfg) is False
    assert counter["requests"] == 1
    assert len(warnings) == 1
    assert "300" in warnings[0]


# --- (b) at t=301 the window is over -> a second request ---


def test_sync_401_reprobes_after_window(fresh_cache, monkeypatch):
    now = {"t": 0.0}
    _clock(monkeypatch, now)
    counter = {"requests": 0}
    _stub_401(monkeypatch, counter)
    warnings = []
    monkeypatch.setattr(tcp.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    cfg = _config()
    fresh_cache.probe(cfg)
    now["t"] = 301.0
    fresh_cache.probe(cfg)
    assert counter["requests"] == 2
    assert len(warnings) == 2


# --- (c) the same pair via probe_async ---


async def test_async_401_probes_once_per_window(fresh_cache, monkeypatch):
    now = {"t": 0.0}
    _clock(monkeypatch, now)
    counter = {"requests": 0}

    async def post(url, json=None, headers=None):
        counter["requests"] += 1
        return _FakeResponse(401, text="unauthorized")

    monkeypatch.setattr(tcp.httpx.AsyncClient, "post", post)

    class _NoopClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, *a, **k):
            counter["requests"] += 1
            return _FakeResponse(401, text="unauthorized")

    monkeypatch.setattr(tcp.httpx, "AsyncClient", lambda *a, **k: _NoopClient())

    warnings = []
    monkeypatch.setattr(tcp.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    cfg = _config()
    assert await fresh_cache.probe_async(cfg) is False
    assert await fresh_cache.probe_async(cfg) is False
    assert counter["requests"] == 1
    assert len(warnings) == 1

    now["t"] = 301.0
    assert await fresh_cache.probe_async(cfg) is False
    assert counter["requests"] == 2
    assert len(warnings) == 2


# --- (d) after the window a 200 with a tool call caches True; later calls make no request ---


def test_success_after_window_caches_true(fresh_cache, monkeypatch):
    now = {"t": 0.0}
    _clock(monkeypatch, now)
    responses = []

    def post(url, json=None, headers=None, timeout=None, **kwargs):
        counter["requests"] += 1
        return responses.pop(0)

    counter = {"requests": 0}
    monkeypatch.setattr(tcp.requests, "post", post)
    warnings = []
    monkeypatch.setattr(tcp.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    cfg = _config()
    responses.append(_FakeResponse(401, text="unauthorized"))
    assert fresh_cache.probe(cfg) is False
    now["t"] = 301.0
    responses.append(_FakeResponse(200, {"choices": [{"message": {"tool_calls": [{"id": "t"}]}}]}))
    assert fresh_cache.probe(cfg) is True
    assert fresh_cache.get_cached(cfg) is True
    assert fresh_cache.probe(cfg) is True
    assert fresh_cache.probe(cfg) is True
    assert counter["requests"] == 2
    assert fresh_cache._auth_unavailable_until.get(fresh_cache._cache_key(cfg)) is None


# --- (e) reset() clears the window ---


def test_reset_clears_the_window(fresh_cache, monkeypatch):
    now = {"t": 0.0}
    _clock(monkeypatch, now)
    counter = {"requests": 0}
    _stub_401(monkeypatch, counter)

    cfg = _config()
    fresh_cache.probe(cfg)
    assert fresh_cache._auth_unavailable_until

    import letta.llm_api.tool_capability_probe as mod

    mod.ToolCapabilityCache.reset()
    singleton = mod.ToolCapabilityCache.instance()
    assert singleton._auth_unavailable_until == {}


# --- M4: the window is per CREDENTIAL, not per endpoint+model ---


def test_keyless_401_does_not_suppress_the_keyed_probe(fresh_cache, monkeypatch):
    """(a) A keyless 401 at t=0, then a KEYED probe at t=10 for the same
    endpoint and model: the keyed one makes a request (the keyless
    refusal must not suppress it)."""
    now = {"t": 0.0}
    _clock(monkeypatch, now)
    counter = {"requests": 0}
    seen_auth = []

    def post(url, json=None, headers=None, timeout=None, **kwargs):
        counter["requests"] += 1
        seen_auth.append(dict(headers or {}).get("Authorization"))
        return _FakeResponse(401, text="unauthorized")

    monkeypatch.setattr(tcp.requests, "post", post)
    warnings = []
    monkeypatch.setattr(tcp.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    # the endpoint is openai-typed => keyless; simulate a vllm-typed
    # config whose key resolves (the keyed probe) by patching the
    # resolver used by _probe_auth_header
    cfg = LLMConfig(
        model="m",
        model_endpoint_type="vllm",
        model_endpoint="http://gw:8000/v1",
        context_window=8192,
        handle="vllm/m",
    )
    assert fresh_cache.probe(cfg) is False  # keyless? resolve_api_key('vllm', ...) may raise
    assert now["t"] < 300

    # now the SAME endpoint+model gets a key: patch the resolver
    monkeypatch.setattr(tcp, "resolve_api_key", lambda *a, **k: "sk-operator-key")
    fresh_cache.probe(cfg)
    # the keyed probe made a request (not suppressed by the keyless window)
    assert counter["requests"] == 2
    assert seen_auth[-1] == "Bearer sk-operator-key"


def test_same_key_twice_makes_one_request(fresh_cache, monkeypatch):
    """(b) The same key twice within the window: one request (the keyed
    window still deduplicates)."""
    now = {"t": 0.0}
    _clock(monkeypatch, now)
    counter = {"requests": 0}

    def post(url, json=None, headers=None, timeout=None, **kwargs):
        counter["requests"] += 1
        return _FakeResponse(401, text="unauthorized")

    monkeypatch.setattr(tcp.requests, "post", post)
    monkeypatch.setattr(tcp, "resolve_api_key", lambda *a, **k: "sk-operator-key")
    warnings = []
    monkeypatch.setattr(tcp.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    cfg = LLMConfig(
        model="m",
        model_endpoint_type="vllm",
        model_endpoint="http://gw:8000/v1",
        context_window=8192,
        handle="vllm/m",
    )
    assert fresh_cache.probe(cfg) is False
    now["t"] = 10.0
    assert fresh_cache.probe(cfg) is False
    assert counter["requests"] == 1
    assert len(warnings) == 1


def test_fingerprint_never_logs_the_raw_key(fresh_cache, monkeypatch, caplog):
    """(c) The fingerprint (sha256[:16]) is what the window dict holds;
    the raw key never appears in any log record."""
    import logging

    now = {"t": 0.0}
    _clock(monkeypatch, now)
    counter = {"requests": 0}

    def post(url, json=None, headers=None, timeout=None, **kwargs):
        counter["requests"] += 1
        return _FakeResponse(401, text="unauthorized")

    monkeypatch.setattr(tcp.requests, "post", post)
    monkeypatch.setattr(tcp, "resolve_api_key", lambda *a, **k: "sk-super-secret-value")
    warnings = []
    monkeypatch.setattr(tcp.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    cfg = LLMConfig(
        model="m",
        model_endpoint_type="vllm",
        model_endpoint="http://gw:8000/v1",
        context_window=8192,
        handle="vllm/m",
    )
    with caplog.at_level(logging.DEBUG):
        fresh_cache.probe(cfg)
    joined = "\n".join(rec.getMessage() for rec in caplog.records) + "\n".join(warnings)
    assert "sk-super-secret-value" not in joined
    # the window dict holds only cache-key|fingerprint, never the key
    for window_key in fresh_cache._auth_unavailable_until:
        assert "sk-super-secret-value" not in window_key
        assert "|" in window_key
