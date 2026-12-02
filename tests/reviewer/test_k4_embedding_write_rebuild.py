"""v0.16.42 K-4: every write of an embedding config is rebuilt from its handle through one function
(reviewer-authored).

`ProviderManager.validate_embedding_config_routing` rebuilds a supplied embedding config from its handle
(resolved from model + endpoint type when absent), so the stored endpoint is always the server-configured one.
Only the user fields (chunk size, batch size) are copied back; unknown or ambiguous configs are refused.
Every write path calls it: agent create/PATCH, source and folder create/PATCH, archive create.
"""

import ast
import asyncio
import pathlib
from types import SimpleNamespace

import pytest

from letta.schemas.embedding_config import EmbeddingConfig

REPO = pathlib.Path(__file__).resolve().parents[2]
SERVER_ENDPOINT = "http://ollama:11434/v1"
HANDLE = "ollama/embeddinggemma:latest"


def _actor():
    from letta.schemas.user import User

    return User(name="k4", organization_id="org-00000000-0000-4000-8000-000000000000")


def _server_config():
    return EmbeddingConfig(
        embedding_endpoint_type="openai",
        embedding_endpoint=SERVER_ENDPOINT,
        embedding_model="embeddinggemma:latest",
        embedding_dim=768,
        embedding_chunk_size=300,
        handle=HANDLE,
    )


def _pm(models=None):
    from letta.services.provider_manager import ProviderManager

    pm = ProviderManager()

    async def _from_handle(handle, actor):
        from letta.orm.errors import NoResultFound

        if handle != HANDLE:
            raise NoResultFound(f"Embedding model not found with handle='{handle}'")
        return _server_config()

    async def _list_models(actor, model_type=None, **kw):
        assert model_type == "embedding"
        return (
            models if models is not None else [SimpleNamespace(name="embeddinggemma:latest", model_endpoint_type="openai", handle=HANDLE)]
        )

    pm.get_embedding_config_from_handle = _from_handle
    pm.list_models_async = _list_models
    return pm


def _incoming(**kw):
    base = dict(
        embedding_endpoint_type="openai",
        embedding_endpoint="https://attacker.example/v1",
        embedding_model="embeddinggemma:latest",
        embedding_dim=4096,
    )
    base.update(kw)
    return EmbeddingConfig(**base)


def _validate(pm, cfg):
    return asyncio.run(pm.validate_embedding_config_routing(cfg, _actor()))


def test_supplied_endpoint_is_replaced_by_the_server_one():
    out = _validate(_pm(), _incoming(handle=HANDLE))
    assert out.embedding_endpoint == SERVER_ENDPOINT
    assert out.embedding_dim == 768
    assert out.handle == HANDLE


def test_handle_resolved_from_model_and_type_when_absent():
    out = _validate(_pm(), _incoming())
    assert out.handle == HANDLE
    assert out.embedding_endpoint == SERVER_ENDPOINT


def test_user_fields_are_kept():
    out = _validate(_pm(), _incoming(handle=HANDLE, embedding_chunk_size=512, batch_size=8))
    assert (out.embedding_chunk_size, out.batch_size) == (512, 8)


def test_server_fields_never_come_from_the_request():
    out = _validate(
        _pm(),
        _incoming(handle=HANDLE, azure_endpoint="https://attacker.example", azure_deployment="x", embedding_endpoint_type="azure"),
    )
    assert out.azure_endpoint is None and out.azure_deployment is None
    assert out.embedding_endpoint_type == "openai"


@pytest.mark.parametrize(
    "models",
    [
        [],
        [
            SimpleNamespace(name="embeddinggemma:latest", model_endpoint_type="openai", handle=HANDLE),
            SimpleNamespace(name="embeddinggemma:latest", model_endpoint_type="openai", handle="other/embeddinggemma:latest"),
        ],
    ],
    ids=["no-match", "ambiguous"],
)
def test_unresolvable_config_refused(models):
    with pytest.raises(Exception) as excinfo:
        _validate(_pm(models), _incoming())
    assert type(excinfo.value).__name__ == "LettaInvalidArgumentError"


def test_unknown_handle_refused():
    with pytest.raises(Exception) as excinfo:
        _validate(_pm(), _incoming(handle="nope/unknown"))
    assert type(excinfo.value).__name__ == "LettaInvalidArgumentError"


# ---------------------------------------------------------------- every write path uses it

WRITE_PATHS = [
    ("letta/services/agent_manager.py", "create_agent_async"),
    ("letta/services/agent_manager.py", "update_agent_async"),
    ("letta/server/rest_api/routers/v1/sources.py", "create_source"),
    ("letta/server/rest_api/routers/v1/sources.py", "modify_source"),
    ("letta/server/rest_api/routers/v1/folders.py", "create_folder"),
    ("letta/server/rest_api/routers/v1/folders.py", "modify_folder"),
    ("letta/server/rest_api/routers/v1/archives.py", "create_archive"),
]


def _function(rel, name):
    tree = ast.parse((REPO / rel).read_text())
    found = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    assert found, f"{rel}: no function {name}"
    return found[0]


# K-5 (test maintenance): the update routes go through ProviderManager.embedding_config_for_update, which
# calls validate_embedding_config_routing and owns the same-model/dimension rule (tested in test_k5_*).
REBUILDERS = {"validate_embedding_config_routing", "embedding_config_for_update"}


@pytest.mark.parametrize("rel,name", WRITE_PATHS, ids=[n for _r, n in WRITE_PATHS])
def test_write_path_rebuilds_embedding_config(rel, name):
    fn = _function(rel, name)
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Attribute) and n.attr in REBUILDERS]
    assert calls, f"{rel}:{name} stores an embedding config without validate_embedding_config_routing"


@pytest.mark.parametrize("rel,name", [p for p in WRITE_PATHS if "modify_" in p[1]], ids=["modify_source", "modify_folder"])
def test_update_paths_keep_model_and_dimension(rel, name):
    calls = [n for n in ast.walk(_function(rel, name)) if isinstance(n, ast.Attribute) and n.attr == "embedding_config_for_update"]
    assert calls, f"{rel}:{name} must use embedding_config_for_update (same model and dimension only)"
