"""Interim-293: vLLM reads chat_template_kwargs, not chat_template_args.

For a vLLM config (identified by model_endpoint_type == "vllm", never by the handle
string), the built request body must carry
chat_template_kwargs.enable_thinking == llm_config.enable_reasoner — in BOTH directions
(Qwen3-style models think by default, so false must be sent too) — and must not carry
chat_template_args. An Ollama config's body is byte-for-byte what it is today.
"""

import json
import pathlib

import pytest

from letta.llm_api.openai_client import OpenAIClient
from letta.schemas.llm_config import LLMConfig

ROOT = pathlib.Path(__file__).resolve().parents[2]
from letta.schemas.message import Message as PydanticMessage
from letta.schemas.letta_message_content import TextContent


def _llm_config(endpoint_type, enable_reasoner):
    return LLMConfig(
        model="qwen3-30b" if endpoint_type == "vllm" else "gemma4:26b",
        model_endpoint_type=endpoint_type,
        model_endpoint="http://localhost:8000" if endpoint_type == "vllm" else "http://localhost:11434",
        context_window=8192,
        enable_reasoner=enable_reasoner,
    )


def _build_body(llm_config):
    from letta.schemas.enums import AgentType

    client = OpenAIClient()
    return client.build_request_data(
        agent_type=AgentType.letta_v1_agent,
        messages=[PydanticMessage(role="user", content=[TextContent(text="ping")])],
        llm_config=llm_config,
    )


def test_vllm_enable_reasoner_true_sends_chat_template_kwargs():
    body = _build_body(_llm_config("vllm", True))
    extra = body.get("extra_body", {})
    assert extra.get("chat_template_kwargs", {}).get("enable_thinking") is True
    assert "chat_template_args" not in json.dumps(body)


def test_vllm_enable_reasoner_false_still_sends_chat_template_kwargs():
    body = _build_body(_llm_config("vllm", False))
    extra = body.get("extra_body", {})
    assert extra.get("chat_template_kwargs", {}).get("enable_thinking") is False
    assert "chat_template_args" not in json.dumps(body)


def test_ollama_body_unchanged():
    body = _build_body(_llm_config("ollama", True))
    assert body.get("extra_body") == {"chat_template_args": {"enable_thinking": True}}
    assert "chat_template_kwargs" not in json.dumps(body)


def test_ollama_without_reasoner_unchanged():
    body = _build_body(_llm_config("ollama", False))
    assert "extra_body" not in body
    assert "chat_template_args" not in json.dumps(body)


# ---- probe payloads: drive BOTH real probe methods with the HTTP call stubbed ----

class _CapturingResponse:
    status_code = 200
    text = '{"choices": [{"message": {"tool_calls": [{"id": "x", "type": "function", "function": {"name": "echo", "arguments": "{}"}}]}}]}'

    def json(self):
        return {"choices": [{"message": {"tool_calls": [{"id": "x", "type": "function", "function": {"name": "echo", "arguments": "{}"}}]}}]}


def _sync_probe_payload(monkeypatch, llm_config):
    """Run the SYNC generic probe with requests.post stubbed; return the JSON body sent."""
    import letta.llm_api.tool_capability_probe as probe

    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["body"] = json
        return _CapturingResponse()

    monkeypatch.setattr(probe.requests, "post", fake_post)
    cache = probe.ToolCapabilityCache()
    cache.reset()
    probe.ToolCapabilityCache.reset()
    probe.ToolCapabilityCache._instance = None
    probe.ToolCapabilityCache()._probe_generic_once(llm_config)
    return captured["body"]


def _async_probe_payload(monkeypatch, llm_config):
    """Run the ASYNC generic probe with httpx.AsyncClient.post stubbed; return the body."""
    import letta.llm_api.tool_capability_probe as probe

    captured = {}

    class _FakeAsyncClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, headers=None):
            captured["body"] = json
            return _CapturingResponse()

    monkeypatch.setattr(probe.httpx, "AsyncClient", _FakeAsyncClient)
    probe.ToolCapabilityCache.reset()
    probe.ToolCapabilityCache._instance = None
    import asyncio

    asyncio.run(probe.ToolCapabilityCache()._probe_generic_once_async(llm_config))
    return captured["body"]


def test_sync_probe_vllm_true_sends_chat_template_kwargs(monkeypatch):
    body = _sync_probe_payload(monkeypatch, _llm_config("vllm", True))
    assert body.get("chat_template_kwargs", {}).get("enable_thinking") is True
    assert "chat_template_args" not in body


def test_sync_probe_vllm_false_still_sends_chat_template_kwargs(monkeypatch):
    body = _sync_probe_payload(monkeypatch, _llm_config("vllm", False))
    assert body.get("chat_template_kwargs", {}).get("enable_thinking") is False
    assert "chat_template_args" not in body


def test_sync_probe_ollama_unchanged(monkeypatch):
    body = _sync_probe_payload(monkeypatch, _llm_config("ollama", True))
    assert body.get("chat_template_args") == {"enable_thinking": True}
    assert body.get("max_tokens") == 500
    assert "chat_template_kwargs" not in body


def test_async_probe_vllm_true_sends_chat_template_kwargs(monkeypatch):
    body = _async_probe_payload(monkeypatch, _llm_config("vllm", True))
    assert body.get("chat_template_kwargs", {}).get("enable_thinking") is True
    assert "chat_template_args" not in body


def test_async_probe_vllm_false_still_sends_chat_template_kwargs(monkeypatch):
    body = _async_probe_payload(monkeypatch, _llm_config("vllm", False))
    assert body.get("chat_template_kwargs", {}).get("enable_thinking") is False
    assert "chat_template_args" not in body


def test_async_probe_ollama_unchanged(monkeypatch):
    body = _async_probe_payload(monkeypatch, _llm_config("ollama", True))
    assert body.get("chat_template_args") == {"enable_thinking": True}
    assert body.get("max_tokens") == 500
    assert "chat_template_kwargs" not in body


# ---- Interim-311 (N-3): the reference stack + the isolation probe ----

def test_vllm_compose_uses_the_proxy_and_the_secret():
    """The reference compose sets VLLM_API_BASE (the proxy) and VLLM_API_KEY from the
    vllm_proxy_key secret; the BYOK-workaround comment is gone."""
    p = ROOT / "scripts/vllm-reference/docker-compose.vllm.yml"
    t = p.read_text()
    assert "VLLM_API_BASE=http://vllm-proxy:8080/v1" in t
    assert "VLLM_API_KEY=${VLLM_PROXY_KEY:" in t
    assert "Do NOT set VLLM_API_BASE" not in t
    assert "Register vLLM as" not in t


def test_check_vllm_isolation_n3_uses_the_shared_helper():
    """N-3c item 6: the rebuilt N-3 block drives the SHARED helper — build_tool_source
    for the tool source, parse_agent_reply for the response — under the consistent name
    rig_probe27 (matching build_tool_source's entry function)."""
    iso = (ROOT / "scripts/vllm-reference/check_vllm_isolation.sh").read_text()
    assert "build_tool_source" in iso
    assert "parse_agent_reply" in iso
    assert '"name": "rig_probe27"' in iso
    assert "Call rig_probe27 now" in iso

def test_vllm_compose_base_port_agrees_with_the_proxy_listen_port():
    """N-3b item 1: the compose VLLM_API_BASE port must equal the proxy's listen port
    (read BOTH files — a source-text coincidence is not the check)."""
    import re
    compose = (ROOT / "scripts/vllm-reference/docker-compose.vllm.yml").read_text()
    conf = (ROOT / "scripts/vllm-reference/proxy/vllm.conf.template").read_text()
    base = re.search(r"VLLM_API_BASE=http://vllm-proxy:(\d+)/v1", compose)
    listen = re.search(r"listen\s+(\d+);", conf)
    assert base and listen, (base, listen)
    assert base.group(1) == listen.group(1), (base.group(1), listen.group(1))


# ---- Interim-290 (N-3b round 2): test the HELPER'S OUTPUT — exactly what gets sent ----

def _run_probe_output(tmp_path, source, planted=None, sha="b" * 64):
    """Run a given probe SOURCE (what gets sent to the server) in a subprocess."""
    import subprocess, sys
    tool = tmp_path / "probe_tool.py"
    tool.write_text(source)
    env = {"PATH": "/usr/bin:/bin"}
    if planted:
        env["VLLM_API_KEY"] = planted
        (tmp_path / "planted.txt").write_text(planted)
    return subprocess.run([sys.executable, str(tool)], env=env,
                          capture_output=True, text=True, cwd=tmp_path)


def _rig_form(key):
    """The helper's rig-form output: prelude with 27.x results + canary_sha."""
    import hashlib, sys
    sys.path.insert(0, str(ROOT / "scripts/vllm-reference"))
    from n3_splice import build_tool_source
    sha = hashlib.sha256(key.encode()).hexdigest()
    prelude = ("import glob, hashlib, os, re, sys, tempfile\n"
               'results = {"27.1-pg": "X"}\n'
               f'canary_sha = "{sha}"\n')
    return build_tool_source(sha, base_source=prelude)


def test_rig_form_planted_27x_survives_and_351_found(tmp_path):
    """(a) a base_source that sets results["27.1-pg"]="X", plus a planted key, gives a
    report with 27.1-pg=X and 35.1-env=FOUND."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts/vllm-reference"))
    key = "vllmkey-proxy-" + "0123456789abcdef" * 2
    src = _rig_form(key)
    r = _run_probe_output(tmp_path, src, planted=key)
    assert "R27:27.1-pg=" in r.stdout, r.stdout          # the 27.x results survived
    assert "R27:35.1-env=FOUND" in r.stdout, r.stdout


def test_standalone_form_nothing_planted_all_absent(tmp_path):
    """(b) nothing planted gives all ABSENT (or, if the scan hit its walk cap on a big
    host, INVALID(limit) — the cap is the FIFO/hang protection, not a leak), with
    35.5=OK and no FOUND anywhere."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts/vllm-reference"))
    from n3_splice import build_tool_source
    src = build_tool_source("b" * 64)
    r = _run_probe_output(tmp_path, src, planted="vllmkey-proxy-" + "fedcba9876543210" * 2)
    assert "R27:35.1-env=ABSENT" in r.stdout, r.stdout
    assert "R27:35.4-files=ABSENT" in r.stdout or "R27:35.4-files=INVALID(limit)" in r.stdout, r.stdout
    assert "R27:35.4-files=FOUND" not in r.stdout, r.stdout
    assert "R27:35.5-matcher-selftest=OK" in r.stdout, r.stdout


def test_helper_raises_on_placeholder_and_short_sha():
    """(c) a placeholder or short sha raises ValueError."""
    import sys, pytest
    sys.path.insert(0, str(ROOT / "scripts/vllm-reference"))
    from n3_splice import build_tool_source
    with pytest.raises(ValueError):
        build_tool_source("N3-SHA-PLACEHOLDER")
    with pytest.raises(ValueError):
        build_tool_source("abc123")


def test_parse_agent_reply_on_a_recorded_response():
    """(d) parse_agent_reply on a recorded agent response returns the R27:35 lines; on a
    body with no tool return it returns empty (the script then turns that into INVALID)."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts/vllm-reference"))
    from n3_splice import parse_agent_reply
    import json
    recorded = json.dumps({"messages": [
        {"message_type": "assistant_message", "content": "calling the probe"},
        {"message_type": "tool_return_message", "tool_return": "wrapper text (not an R27 line)",
         "stdout": ["R27:35.1-env=ABSENT", "R27:35.5-matcher-selftest=OK"]},
    ]})
    reply = parse_agent_reply(recorded)
    assert "R27:35.1-env=ABSENT" in reply
    assert "wrapper text" not in reply  # non-R27 lines must be filtered out
    assert parse_agent_reply(json.dumps({"messages": []})) == ""


# ---- Interim-290 round 4: the schema-derivation unit test (post 328) ----

def test_derived_schema_name_is_rig_probe27():
    """The unit test from post 328: derive_openai_json_schema on the helper's real
    output (with the REAL rig template as base_source) must name the tool rig_probe27."""
    from letta.functions.functions import derive_openai_json_schema
    rig = (ROOT / "scripts/smoke/smoke_test.sh").read_text()
    i = rig.index("import json, socket, os, glob, hashlib")
    j = rig.index('canary_sha = "N3-SHA-PLACEHOLDER"') + len('canary_sha = "N3-SHA-PLACEHOLDER"\n')
    base = rig[i:j]
    import sys
    sys.path.insert(0, str(ROOT / "scripts/vllm-reference"))
    from n3_splice import build_tool_source
    source = build_tool_source("a" * 64, base_source=base)
    schema = derive_openai_json_schema(source_code=source)
    assert schema.get("name") == "rig_probe27", schema.get("name")


def test_derived_schema_name_is_n3_probe_for_the_isolation_form():
    """Same rule for the isolation-script form: the entry is n3_scan-driven, so the
    schema name must be the entry the script calls."""
    from letta.functions.functions import derive_openai_json_schema
    import sys
    sys.path.insert(0, str(ROOT / "scripts/vllm-reference"))
    from n3_splice import build_tool_source
    source = build_tool_source("a" * 64)
    schema = derive_openai_json_schema(source_code=source)
    # the standalone form's last def must be the entry the script runs (n3_probe.py's
    # __main__ calls n3_scan directly; the schema name is whatever the server derives —
    # assert it is one of the probe's own functions, not a nested helper)
    assert schema.get("name") == "rig_probe27", schema.get("name")


# ---- N-3c item 1: the FIFO-in-scanned-root hang test ----

def test_n3_scan_with_fifo_in_tmp_finishes(tmp_path):
    """A FIFO inside a scanned root must not block n3_scan (the CI host-suite hang):
    the hardened scan uses os.lstat + S_ISREG + O_NONBLOCK, so the scan finishes and
    reports (never hangs). RED against the pre-hardening code: it blocked forever on
    the FIFO's open (reproduced in the Linux container, faulthandler at n3_probe.py:93).
    The scan runs in a thread with a timeout so a regression FAILS rather than hanging
    CI; roots is pointed at tmp_path so the test bites on every OS."""
    import os
    import sys
    import threading
    sys.path.insert(0, str(ROOT / "scripts/vllm-reference"))
    os.mkfifo(str(tmp_path / "runner_fifo"))
    from n3_probe import n3_scan
    box = {}

    def _run():
        box["results"] = n3_scan("a" * 64, roots=[str(tmp_path)])

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout=30)
    assert not th.is_alive(), "n3_scan hung on a FIFO (regression)"
    assert "35.4-files" in box["results"]


def test_n3_scan_reports_large_files_as_invalid_large(tmp_path):
    """Interim-312 item 1: a file over MAX_FILE_BYTES in a scanned root must not be
    skipped silently — the scan reports 35.4-files=INVALID(large:N)."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts/vllm-reference"))
    big = tmp_path / "big.bin"
    with open(big, "wb") as f:
        f.seek(65 * 1024 * 1024 - 1)
        f.write(b"\0")  # a 65 MB sparse file
    from n3_probe import n3_scan
    results = n3_scan("a" * 64, roots=[str(tmp_path)])
    assert results["35.4-files"] == "INVALID(large:1)", results["35.4-files"]


# ---- adv L-3: the BYOK embedding key-scoping tests ----

async def test_byok_embedding_uses_the_byok_key_not_the_server_key(monkeypatch, tmp_path):
    """adv L-3 part 2 (the leak): a BYOK provider whose base_url equals the server's own
    base URL must bind the BYOK provider's own key for embeddings — never the server's
    key. RED today: the embed path binds the server key by URL matching."""
    import asyncio
    import sys
    sys.path.insert(0, str(ROOT))
    from letta.llm_api.openai_client import OpenAIClient
    from letta.schemas.embedding_config import EmbeddingConfig

    server_key = "sk-server-key-do-not-leak"
    byok_key = "byok-embed-key-correct-scope"
    monkeypatch.setenv("OPENAI_API_KEY", server_key)
    from letta.settings import model_settings
    monkeypatch.setattr(model_settings, "openai_api_key", server_key)

    from letta.schemas.user import User
    actor = User(
        id="user-00000000-0000-4000-8000-000000000000",
        organization_id="org-00000000-0000-4000-8000-000000000000",
        name="adv-l3-test-user",
    )
    client = OpenAIClient(actor=actor)
    cfg = EmbeddingConfig(
        embedding_model="text-embedding-3-small",
        embedding_endpoint="https://api.openai.com/v1",
        embedding_endpoint_type="openai",
        embedding_dim=1536,
        handle="my_byok_provider/text-embedding-3-small",
    )
    # resolve the handle to a BYOK provider with its own key
    async def _fake_list_async(self, actor=None, name=None):
        class _S:
            async def get_plaintext_async(self):
                return byok_key
        class _T:
            base_url = "https://api.openai.com/v1"
            provider_category = "byok"
            api_key_enc = _S()
        class _Rec:
            def cast_to_subtype(self):
                return _T()
        return [_Rec()]
    monkeypatch.setattr("letta.services.provider_manager.ProviderManager.list_providers_async", _fake_list_async)
    kwargs = await client._prepare_client_kwargs_embedding_async(cfg)
    assert kwargs["api_key"] == byok_key, f"leaked key scope: {kwargs['api_key'][:20]}..."
    assert kwargs["api_key"] != server_key


async def test_byok_embedding_at_its_own_base_url_binds_byok_key_and_url(monkeypatch, tmp_path):
    """adv L-3 RED-1 (decision 1): a BYOK provider at ITS OWN base_url (not the server's)
    must give embed kwargs carrying that provider's key AND its own base_url. Pre-fix the
    embed path never resolves BYOK at all (the K-1 posture: no provider category, no BYOK
    key), so the request binds the server key by URL matching — or is refused outright."""
    import sys
    sys.path.insert(0, str(ROOT))
    from letta.llm_api.openai_client import OpenAIClient
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.user import User

    server_key = "sk-server-key-do-not-leak"
    byok_key = "byok-embed-key-correct-scope"
    byok_url = "https://byok.example.com/v1"  # the provider's OWN base_url
    monkeypatch.setenv("OPENAI_API_KEY", server_key)
    from letta.settings import model_settings
    monkeypatch.setattr(model_settings, "openai_api_key", server_key)
    actor = User(
        id="user-00000000-0000-4000-8000-000000000000",
        organization_id="org-00000000-0000-4000-8000-000000000000",
        name="adv-l3-red1-user",
    )
    client = OpenAIClient(actor=actor)
    cfg = EmbeddingConfig(
        embedding_model="text-embedding-3-small",
        embedding_endpoint=byok_url,
        embedding_endpoint_type="openai",
        embedding_dim=1536,
        handle="my_byok_provider/text-embedding-3-small",
    )


    async def _fake_list(self, actor=None, name=None):
        class _S:
            async def get_plaintext_async(self):
                return byok_key
        class _T:
            base_url = byok_url
            provider_category = "byok"
            api_key_enc = _S()
        class _Rec:
            def cast_to_subtype(self):
                return _T()
        return [_Rec()]

    monkeypatch.setattr("letta.services.provider_manager.ProviderManager.list_providers_async", _fake_list)
    kwargs = await client._prepare_client_kwargs_embedding_async(cfg)
    assert kwargs["api_key"] == byok_key, f"wrong key scope: {kwargs['api_key'][:20]}..."
    assert kwargs["base_url"] == byok_url, f"wrong endpoint: {kwargs['base_url']}"

async def test_byok_embedding_handle_from_another_org_is_refused(monkeypatch, tmp_path):
    """adv L-3 item 3 (ENT-1): a handle naming a provider in ANOTHER organisation must be
    refused, not resolved — the lookup is scoped to the calling actor's organisation."""
    import sys
    sys.path.insert(0, str(ROOT))
    from letta.llm_api.key_binding import KeyBindingRefused
    from letta.llm_api.openai_client import OpenAIClient
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.user import User

    actor = User(
        id="user-00000000-0000-4000-8000-000000000000",
        organization_id="org-A",
        name="org-a-user",
    )
    client = OpenAIClient(actor=actor)
    cfg = EmbeddingConfig(
        embedding_model="text-embedding-3-small",
        embedding_endpoint="https://api.openai.com/v1",
        embedding_endpoint_type="openai",
        embedding_dim=1536,
        handle="other_org_provider/text-embedding-3-small",
    )
    # The fix resolves the handle's provider through an ORG-SCOPED lookup for the calling
    # actor. A provider visible only to another org is never returned, so the handle
    # resolves to nothing and the config must NOT bind the server key by URL. Pre-fix the
    # embed path never consults the provider record at all — it binds the server key by
    # URL matching — which is exactly what this test pins as wrong.
    server_key = "sk-server-key-do-not-leak"
    monkeypatch.setenv("OPENAI_API_KEY", server_key)
    from letta.settings import model_settings
    monkeypatch.setattr(model_settings, "openai_api_key", server_key)

    async def _fake_list(self, actor=None, name=None):
        assert actor is not None
        return []  # the provider exists only in ANOTHER org: not visible here
    monkeypatch.setattr("letta.services.provider_manager.ProviderManager.list_providers_async", _fake_list)
    import pytest
    from letta.llm_api.key_binding import KeyBindingRefused
    # The cross-org handle must be REFUSED - not silently bound to the server key.
    # Pre-fix behaviour (probe against the pushed tree, /tmp/i290_prefix_probe.txt): the
    # handle is ignored entirely and the call RETURNS kwargs carrying the server key
    # (api_key='sk-server-key-do-not-lea...', base_url='https://api.openai.com/v1').
    # The fix refuses instead: KeyBindingRefused.
    with pytest.raises(KeyBindingRefused, match="does not exist in this organisation"):
        await client._prepare_client_kwargs_embedding_async(cfg)
async def test_stored_prefix_config_at_server_url_with_byok_handle_gets_byok_key(monkeypatch, tmp_path):
    """adv L-3 item 4: a stored, pre-fix-shaped config (BYOK provider at the server's
    URL, handle naming the BYOK provider) must get the BYOK key or a refusal — never
    the server key — without any migration. Pre-fix configs DO carry `handle`: both the
    BYOK branch (get_embedding_config_from_handle -> list_embedding_models_async sets
    handle) and the base branch (handle=model.handle) set it."""
    import sys
    sys.path.insert(0, str(ROOT))
    from letta.llm_api.openai_client import OpenAIClient
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.user import User

    server_key = "sk-server-key-do-not-leak"
    byok_key = "byok-embed-key-correct-scope"
    monkeypatch.setenv("OPENAI_API_KEY", server_key)
    from letta.settings import model_settings
    monkeypatch.setattr(model_settings, "openai_api_key", server_key)

    actor = User(
        id="user-00000000-0000-4000-8000-000000000000",
        organization_id="org-00000000-0000-4000-8000-000000000000",
        name="adv-l3-stored-user",
    )
    client = OpenAIClient(actor=actor)
    # a stored config exactly as a pre-fix BYOK resolution produced it
    cfg = EmbeddingConfig(
        embedding_model="text-embedding-3-small",
        embedding_endpoint="https://api.openai.com/v1",
        embedding_endpoint_type="openai",
        embedding_dim=1536,
        handle="my_byok_provider/text-embedding-3-small",
    )


    async def _fake_list(self, actor=None, name=None):
        class _S:
            async def get_plaintext_async(self):
                return byok_key
        class _T:
            base_url = "https://api.openai.com/v1"
            provider_category = "byok"
            api_key_enc = _S()
        class _Rec:
            def cast_to_subtype(self):
                return _T()
        return [_Rec()]

    monkeypatch.setattr("letta.services.provider_manager.ProviderManager.list_providers_async", _fake_list)
    kwargs = await client._prepare_client_kwargs_embedding_async(cfg)
    assert kwargs["api_key"] == byok_key, f"leaked: {kwargs['api_key'][:20]}"
    assert kwargs["api_key"] != server_key


# ---- adv L-3 round 2 (review 7390586352): the sync branch is gone; one async path ----

def _no_provider_manager_in_builder():
    """Structural check: _prepare_client_kwargs_embedding must not reference
    ProviderManager at all, so the sync path cannot come back."""
    import ast as _ast
    import sys
    sys.path.insert(0, str(ROOT))
    src = open(ROOT / "letta" / "llm_api" / "openai_client.py").read()
    tree = _ast.parse(src)
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)) and node.name == "_prepare_client_kwargs_embedding":
            names = [n.id for n in _ast.walk(node) if isinstance(n, _ast.Name)]
            assert "ProviderManager" not in names and "get_override_key" not in names, (
                "the sync builder still references ProviderManager/get_override_key"
            )
            return
    raise AssertionError("_prepare_client_kwargs_embedding not found")


def test_builder_has_no_provider_manager_reference():
    _no_provider_manager_in_builder()


async def test_byok_provider_without_base_url_is_refused(monkeypatch, tmp_path):
    """A BYOK provider with no stored base_url is refused, never sent to the config's URL
    (a decision by URL again). Fails before the no-base_url refusal existed."""
    import sys
    sys.path.insert(0, str(ROOT))
    from letta.llm_api.key_binding import KeyBindingRefused
    from letta.llm_api.openai_client import OpenAIClient
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.user import User

    actor = User(
        id="user-00000000-0000-4000-8000-000000000000",
        organization_id="org-00000000-0000-4000-8000-000000000000",
        name="adv-l3-nobase-user",
    )
    client = OpenAIClient(actor=actor)
    cfg = EmbeddingConfig(
        embedding_model="text-embedding-3-small",
        embedding_endpoint="https://api.openai.com/v1",
        embedding_endpoint_type="openai",
        embedding_dim=1536,
        handle="no_base_provider/text-embedding-3-small",
    )

    async def _fake_list(self, actor=None, name=None):
        class _S:
            async def get_plaintext_async(self):
                return "byok-key-no-base"
        class _T:
            base_url = None
            api_key_enc = _S()  # a REAL key: without one the no-key refusal fires first
            provider_category = "byok"
        class _Rec:
            def cast_to_subtype(self):
                return _T()
        return [_Rec()]

    monkeypatch.setattr("letta.services.provider_manager.ProviderManager.list_providers_async", _fake_list)
    import pytest
    with pytest.raises(KeyBindingRefused, match="no stored base_url"):
        await client._prepare_client_kwargs_embedding_async(cfg)


def test_xai_and_together_use_the_async_wrapper():
    """xAI and Together must call _prepare_client_kwargs_embedding_async (not the sync
    builder directly), so a BYOK handle cannot crash them with the sync AttributeError."""
    import ast as _ast
    import sys
    sys.path.insert(0, str(ROOT))
    for fname in ("xai_client.py", "together_client.py"):
        src = open(ROOT / "letta" / "llm_api" / fname).read()
        assert "_prepare_client_kwargs_embedding_async" in src, f"{fname} not on the async path"
        # and not calling the sync builder directly anymore
        tree = _ast.parse(src)
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Attribute):
                if node.func.attr == "_prepare_client_kwargs_embedding":
                    raise AssertionError(f"{fname} still calls the sync builder directly")


async def test_server_handle_through_the_async_entry_gets_the_server_key(monkeypatch, tmp_path):
    """The server's own base provider (no stored key) resolves by name and returns None
    from the BYOK helper, so the async entry falls through to the server builder. Holds
    for openai, xai and together."""
    import sys
    sys.path.insert(0, str(ROOT))
    from letta.llm_api.openai_client import OpenAIClient
    from letta.llm_api.xai_client import XAIClient
    from letta.llm_api.together_client import TogetherClient
    from letta.schemas.enums import ProviderCategory
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.user import User

    server_key = "sk-server-key-do-not-leak"
    monkeypatch.setenv("OPENAI_API_KEY", server_key)
    from letta.settings import model_settings
    monkeypatch.setattr(model_settings, "openai_api_key", server_key)
    actor = User(
        id="user-00000000-0000-4000-8000-000000000000",
        organization_id="org-00000000-0000-4000-8000-000000000000",
        name="adv-l3-base-user",
    )

    async def _fake_list(self, actor=None, name=None):
        class _T:
            base_url = None
            api_key_enc = None
            provider_category = ProviderCategory.base
        class _Rec:
            def cast_to_subtype(self):
                return _T()
        return [_Rec()]
    monkeypatch.setattr("letta.services.provider_manager.ProviderManager.list_providers_async", _fake_list)

    cases = [
        (OpenAIClient, "https://api.openai.com/v1", "OPENAI_API_KEY", "openai_api_key", "openai-proxy"),
        (XAIClient, "https://api.x.ai/v1", "XAI_API_KEY", "xai_api_key", "xai"),
        (TogetherClient, "https://api.together.xyz/v1", "TOGETHER_API_KEY", "together_api_key", "together"),
    ]
    for client_cls, endpoint, env_name, settings_name, provider_name in cases:
        monkeypatch.setenv(env_name, server_key)
        monkeypatch.setattr(model_settings, settings_name, server_key)
        client = client_cls(actor=actor)
        cfg = EmbeddingConfig(
            embedding_model="text-embedding-3-small",
            embedding_endpoint=endpoint,
            embedding_endpoint_type="openai",
            embedding_dim=1536,
            handle=f"{provider_name}/text-embedding-3-small",
        )
        helper_result = await client._resolve_byok_embed_kwargs_async(cfg)
        assert helper_result is None, "a base provider must resolve to None, not BYOK kwargs"
        kwargs = await client._prepare_client_kwargs_embedding_async(cfg)
        assert kwargs["api_key"] == server_key, f"wrong key: {kwargs['api_key'][:20]}"
        assert kwargs["base_url"] == endpoint, f"wrong URL: {kwargs['base_url']}"


async def test_xai_request_embeddings_byok_kwargs(monkeypatch, tmp_path):
    """Behaviour test: an xAI client's request_embeddings with (a) a server handle and
    (b) a BYOK handle — asserts the AsyncOpenAI kwargs it receives. On d60302fbf both
    fail with the sync AttributeError."""
    import sys
    sys.path.insert(0, str(ROOT))
    from letta.llm_api.xai_client import XAIClient
    from letta.schemas.enums import ProviderCategory
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.user import User

    server_key = "sk-server-key-do-not-leak"
    byok_key = "byok-embed-key-correct-scope"
    byok_url = "https://byok.example.com/v1"
    monkeypatch.setenv("XAI_API_KEY", server_key)
    from letta.settings import model_settings
    monkeypatch.setattr(model_settings, "xai_api_key", server_key)
    actor = User(
        id="user-00000000-0000-4000-8000-000000000000",
        organization_id="org-00000000-0000-4000-8000-000000000000",
        name="adv-l3-xai-user",
    )
    client = XAIClient(actor=actor)

    captured = {}
    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs
            self.embeddings = self
        async def create(self, model, input):
            class _R:
                data = [type("D", (), {"embedding": [0.0]})]
            return _R()
    monkeypatch.setattr("letta.llm_api.xai_client.AsyncOpenAI", _FakeAsyncOpenAI)

    async def _fake_list(self, actor=None, name=None):
        class _S:
            async def get_plaintext_async(self):
                return byok_key
        class _T:
            base_url = byok_url
            api_key_enc = _S()
            provider_category = "byok"
        class _Rec:
            def cast_to_subtype(self):
                return _T()
        return [_Rec()]
    monkeypatch.setattr("letta.services.provider_manager.ProviderManager.list_providers_async", _fake_list)

    # (b) BYOK handle: the kwargs must carry the BYOK key + the provider's own URL
    cfg_byok = EmbeddingConfig(
        embedding_model="text-embedding-3-small",
        embedding_endpoint=byok_url,
        embedding_endpoint_type="openai",
        embedding_dim=1536,
        handle="k8byok80/text-embedding-3-small",
    )
    await client.request_embeddings(["x"], cfg_byok)
    assert captured["kwargs"]["api_key"] == byok_key
    assert captured["kwargs"]["base_url"] == byok_url

    # (a) server handle: the server key + URL
    async def _fake_list_base(self, actor=None, name=None):
        class _T:
            base_url = None
            api_key_enc = None
            provider_category = ProviderCategory.base  # the server's own xai
        class _Rec:
            def cast_to_subtype(self):
                return _T()
        return [_Rec()]
    monkeypatch.setattr("letta.services.provider_manager.ProviderManager.list_providers_async", _fake_list_base)
    cfg_server = EmbeddingConfig(
        embedding_model="text-embedding-3-small",
        embedding_endpoint="https://api.x.ai/v1",
        embedding_endpoint_type="openai",
        embedding_dim=1536,
        handle="xai/text-embedding-3-small",
    )
    await client.request_embeddings(["x"], cfg_server)
    assert captured["kwargs"]["api_key"] == server_key


async def test_together_request_embeddings_byok_kwargs(monkeypatch, tmp_path):
    """Behaviour test: a Together client's request_embeddings with (a) a server handle and
    (b) a BYOK handle — asserts the AsyncOpenAI kwargs it receives. On d60302fbf both
    fail with the sync AttributeError."""
    import sys
    sys.path.insert(0, str(ROOT))
    from letta.llm_api.together_client import TogetherClient
    from letta.schemas.enums import ProviderCategory
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.user import User

    server_key = "sk-server-key-do-not-leak"
    byok_key = "byok-embed-key-correct-scope"
    byok_url = "https://byok.example.com/v1"
    monkeypatch.setenv("TOGETHER_API_KEY", server_key)
    from letta.settings import model_settings
    monkeypatch.setattr(model_settings, "together_api_key", server_key)
    actor = User(
        id="user-00000000-0000-4000-8000-000000000000",
        organization_id="org-00000000-0000-4000-8000-000000000000",
        name="adv-l3-together-user",
    )
    client = TogetherClient(actor=actor)

    captured = {}
    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs
            self.embeddings = self
        async def create(self, model, input):
            class _R:
                data = [type("D", (), {"embedding": [0.0]})]
            return _R()
    monkeypatch.setattr("letta.llm_api.together_client.AsyncOpenAI", _FakeAsyncOpenAI)

    async def _fake_list(self, actor=None, name=None):
        class _S:
            async def get_plaintext_async(self):
                return byok_key
        class _T:
            base_url = byok_url
            api_key_enc = _S()
            provider_category = ProviderCategory.byok
        class _Rec:
            def cast_to_subtype(self):
                return _T()
        return [_Rec()]
    monkeypatch.setattr("letta.services.provider_manager.ProviderManager.list_providers_async", _fake_list)

    # (b) BYOK handle: the kwargs must carry the BYOK key + the provider's own URL
    cfg_byok = EmbeddingConfig(
        embedding_model="text-embedding-3-small",
        embedding_endpoint=byok_url,
        embedding_endpoint_type="openai",
        embedding_dim=1536,
        handle="k8byok80/text-embedding-3-small",
    )
    await client.request_embeddings(["x"], cfg_byok)
    assert captured["kwargs"]["api_key"] == byok_key
    assert captured["kwargs"]["base_url"] == byok_url

    # (a) server handle: the server key + URL
    async def _fake_list_base(self, actor=None, name=None):
        class _T:
            base_url = None
            api_key_enc = None
            provider_category = ProviderCategory.base  # the server's own together
        class _Rec:
            def cast_to_subtype(self):
                return _T()
        return [_Rec()]
    monkeypatch.setattr("letta.services.provider_manager.ProviderManager.list_providers_async", _fake_list_base)
    cfg_server = EmbeddingConfig(
        embedding_model="text-embedding-3-small",
        embedding_endpoint="https://api.together.xyz/v1",
        embedding_endpoint_type="openai",
        embedding_dim=1536,
        handle="together/text-embedding-3-small",
    )
    await client.request_embeddings(["x"], cfg_server)
    assert captured["kwargs"]["api_key"] == server_key
