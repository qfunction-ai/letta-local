"""v0.16.42 K-9: a BYOK provider's model handles can't take over the server's (reviewer-authored).

K-8 run 3 (review issue, 1 December): a BYOK OpenAI provider with a custom base URL listed its model as
openai-proxy/<model>, the server's own handle, and a handle lookup preferred the org's own model. While that
BYOK provider existed, an agent on the server's handle sent its chat to the BYOK provider's endpoint; agents
created earlier re-resolve their handle on every run. The fix, one layer per test group:
1. Provider.get_handle: a BYOK provider's handles always start with its own name.
2. create_provider_async: a BYOK provider may not take a server handle prefix as its name.
3. get_model_by_handle_async: a server (global) model wins a shared handle.
4. Migration c41f9e2a7b3d renames stored BYOK handles and re-points or returns agents (tested on Postgres
   by the reviewer; here: wiring, chain and SQL shape).
"""

import asyncio
import inspect
import pathlib
import re
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "alembic/versions/c41f9e2a7b3d_byok_handles_use_provider_name.py"


@pytest.fixture
def no_model_specs(monkeypatch):
    import letta.model_specs.litellm_model_specs as specs

    async def _none(*args, **kwargs):
        return {}

    monkeypatch.setattr(specs, "load_model_specs", _none)


def _openai(name, category, base_url):
    from letta.schemas.enums import ProviderType
    from letta.schemas.providers.openai import OpenAIProvider

    return OpenAIProvider(name=name, provider_type=ProviderType.openai, provider_category=category, base_url=base_url, api_key="x")


# ---- 1. handles


def test_byok_openai_custom_base_url_lists_its_own_name(no_model_specs):
    from letta.schemas.enums import ProviderCategory

    p = _openai("k8byok", ProviderCategory.byok, "http://keysink:8081/v1")
    configs = asyncio.run(p._list_llm_models([{"id": "k8-model", "context_length": 8192}]))
    assert [c.handle for c in configs] == ["k8byok/k8-model"]


def test_base_openai_custom_base_url_keeps_openai_proxy(no_model_specs):
    from letta.schemas.enums import ProviderCategory

    p = _openai("openai", ProviderCategory.base, "http://keysink:8080/v1")
    configs = asyncio.run(p._list_llm_models([{"id": "k8-model", "context_length": 8192}]))
    assert [c.handle for c in configs] == ["openai-proxy/k8-model"]


@pytest.mark.parametrize("fixed", ["openai-proxy", "baseten", "custom"])
def test_byok_ignores_every_fixed_prefix(fixed):
    from letta.schemas.enums import ProviderCategory

    byok = _openai("mine", ProviderCategory.byok, "http://x/v1")
    base = _openai("openai", ProviderCategory.base, "http://x/v1")
    assert byok.get_handle("m", base_name=fixed) == "mine/m"
    assert base.get_handle("m", base_name=fixed) == f"{fixed}/m"


def test_byok_vllm_handle_base_is_ignored():
    from letta.schemas.enums import ProviderCategory, ProviderType
    from letta.schemas.providers.vllm import VLLMProvider

    byok = VLLMProvider(name="myvllm", provider_type=ProviderType.vllm, provider_category=ProviderCategory.byok, base_url="http://v/v1", handle_base="custom")
    base = VLLMProvider(name="vllm", provider_type=ProviderType.vllm, provider_category=ProviderCategory.base, base_url="http://v/v1", handle_base="custom")
    assert byok.get_handle("m", base_name=byok.handle_base) == "myvllm/m"
    assert base.get_handle("m", base_name=base.handle_base) == "custom/m"


def test_byok_embedding_handles_unchanged():
    from letta.schemas.enums import ProviderCategory

    assert _openai("mine", ProviderCategory.byok, "http://x/v1").get_handle("text-embedding-3-small", is_embedding=True) == "mine/text-embedding-3-small"


# ---- 2. names


@pytest.mark.parametrize("name", ["openai-proxy", "baseten", "letta"])
def test_reserved_prefixes_are_refused(name):
    from letta.services.provider_manager import byok_name_conflict

    assert byok_name_conflict(name, set(), set())


def test_names_of_base_providers_and_their_handle_prefixes_are_refused():
    from letta.services.provider_manager import byok_name_conflict

    assert "existing base provider" in byok_name_conflict("openai", {"openai"}, set())
    assert "server model handles" in byok_name_conflict("custom", set(), {"custom"})
    assert "contains '/'" in byok_name_conflict("team/a", set(), set())  # F2
    assert byok_name_conflict("team-a", set(), set()) is None
    assert byok_name_conflict("k8byok", {"openai"}, {"openai-proxy", "custom"}) is None


def test_create_provider_checks_the_name_for_byok():
    from letta.services.provider_manager import ProviderManager

    src = inspect.getsource(ProviderManager.create_provider_async)
    byok_branch = src.split("if is_byok:", 1)[1].split("else:", 1)[0]
    assert "byok_name_conflict(" in byok_branch
    assert 'ProviderModelORM.handle.startswith(f"{request.name}/", autoescape=True)' in byok_branch
    assert "ProviderModelORM.organization_id.is_(None)" in byok_branch


# ---- 3. lookup


def _m(org):
    return SimpleNamespace(organization_id=org)


def test_a_server_model_wins_a_shared_handle():
    from letta.services.provider_manager import pick_model_for_handle

    server, own = _m(None), _m("org-1")
    assert pick_model_for_handle([own, server], "org-1") is server
    assert pick_model_for_handle([server, own], "org-1") is server
    assert pick_model_for_handle([own], "org-1") is own
    assert pick_model_for_handle([_m("org-2")], "org-1") is None
    assert pick_model_for_handle([], "org-1") is None


def test_handle_lookup_uses_the_server_first_rule():
    from letta.services.provider_manager import ProviderManager

    src = inspect.getsource(ProviderManager.get_model_by_handle_async)
    assert "pick_model_for_handle(models, actor.organization_id)" in src
    assert "Prioritize org-specific" not in src


# ---- 4. migration and audit


def test_audit_event_type_for_the_migration():
    from letta.security.audit import SecurityEventType

    assert SecurityEventType.MODEL_ROUTE_MIGRATED.value == "model_route_migrated"


def _rev(path):
    text = path.read_text()
    rev = re.search(r'^revision: str = "([0-9a-f]+)"', text, re.M)
    down = re.search(r'^down_revision: Union\[str, None\] = "([0-9a-f]+)"', text, re.M)
    return (rev.group(1) if rev else None), (down.group(1) if down else None)


def test_migration_follows_p0_3_and_is_the_only_head():
    assert MIGRATION.exists()
    assert _rev(MIGRATION) == ("c41f9e2a7b3d", "1877043c8c52")
    children = [p.name for p in (ROOT / "alembic/versions").glob("*.py") if _rev(p)[1] == "c41f9e2a7b3d"]
    # v0.16.43 DS-1 follows it (test_ds1_legacy_plaintext.py keeps that one the only head)
    assert children == ["e7d1a3b5c9f2_clear_legacy_plaintext_secrets.py"], children


def test_migration_is_one_postgres_statement_with_an_audit_trail():
    text = MIGRATION.read_text()
    assert 'if bind.dialect.name != "postgresql":' in text
    assert text.count("op.execute(") == 1 and "op.execute(MIGRATE_SQL)" in text
    assert "DO $$" in text
    assert "p.provider_category = 'byok'" in text
    assert "NOT starts_with(pm.handle, p.name || '/')" in text  # names may contain "/" (F2)
    assert "'model_route_migrated'" in text
    assert "'pinned_to_byok'" in text and "'returned_to_server'" in text
    assert "a.llm_config->>'provider_name' = m.provider_name" in text
    assert "(a._created_by_id IS NOT NULL AND a._created_by_id = m.provider_owner)" in text  # no NULL match (F2)
    assert "COMPACTION_SQL" in text and "CONVERSATIONS_SQL" in text and "'shadowed_by_server'" in text
