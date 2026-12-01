"""v0.16.42 K-5: repair routes for stored embedding configs (reviewer-authored).

Source, folder and archive updates accept an `embedding` handle. `ProviderManager.embedding_config_for_update`
resolves it (or a supplied config) to the server's config for that model, keeps the current user fields on a
handle repair, and accepts only the same model and dimension: existing passages were embedded with them.
"""

import ast
import asyncio
import pathlib

import pytest

from letta.schemas.embedding_config import EmbeddingConfig

REPO = pathlib.Path(__file__).resolve().parents[2]
SERVER_ENDPOINT = "http://ollama:11434/v1"
HANDLE = "ollama/embeddinggemma:latest"
OTHER = "ollama/nomic-embed-text:latest"


def _actor():
    from letta.schemas.user import User

    return User(name="k5", organization_id="org-00000000-0000-4000-8000-000000000000")


def _cfg(model="embeddinggemma:latest", dim=768, endpoint=SERVER_ENDPOINT, handle=HANDLE, **kw):
    return EmbeddingConfig(
        embedding_endpoint_type="openai",
        embedding_endpoint=endpoint,
        embedding_model=model,
        embedding_dim=dim,
        handle=handle,
        **kw,
    )


def _pm():
    from letta.services.provider_manager import ProviderManager

    pm = ProviderManager()
    table = {HANDLE: _cfg(), OTHER: _cfg(model="nomic-embed-text:latest", dim=768, handle=OTHER)}

    async def _from_handle(handle, actor):
        from letta.orm.errors import NoResultFound

        if handle not in table:
            raise NoResultFound(f"Embedding model not found with handle='{handle}'")
        return table[handle].model_copy()

    pm.get_embedding_config_from_handle = _from_handle
    return pm


def _update(current, config=None, handle=None):
    return asyncio.run(_pm().embedding_config_for_update(current, config, handle, _actor()))


STALE = dict(endpoint="http://localhost:11434/v1", embedding_chunk_size=512, batch_size=8)


def test_handle_repairs_a_stale_endpoint_and_keeps_user_fields():
    out = _update(_cfg(**STALE), handle=HANDLE)
    assert out.embedding_endpoint == SERVER_ENDPOINT
    assert (out.embedding_chunk_size, out.batch_size) == (512, 8)


def test_supplied_config_is_rebuilt_from_its_handle():
    out = _update(_cfg(**STALE), config=_cfg(endpoint="https://attacker.example/v1"))
    assert out.embedding_endpoint == SERVER_ENDPOINT


def test_no_embedding_change_returns_none():
    assert _update(_cfg()) is None


@pytest.mark.parametrize(
    "current,handle",
    [
        (_cfg(), OTHER),  # different model
        (_cfg(dim=1024), HANDLE),  # different dimension
    ],
    ids=["model", "dimension"],
)
def test_model_or_dimension_change_refused(current, handle):
    with pytest.raises(Exception) as excinfo:
        _update(current, handle=handle)
    assert type(excinfo.value).__name__ == "LettaInvalidArgumentError"


def test_unknown_handle_refused():
    with pytest.raises(Exception) as excinfo:
        _update(_cfg(), handle="nope/unknown")
    assert type(excinfo.value).__name__ == "LettaInvalidArgumentError"


def test_nothing_to_repair_refused():
    with pytest.raises(Exception) as excinfo:
        _update(None, handle=HANDLE)
    assert type(excinfo.value).__name__ == "LettaInvalidArgumentError"


# ---------------------------------------------------------------- the routes and schemas


def _function(rel, name):
    tree = ast.parse((REPO / rel).read_text())
    found = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    assert found, f"{rel}: no function {name}"
    return found[0]


@pytest.mark.parametrize(
    "rel,name",
    [
        ("letta/server/rest_api/routers/v1/sources.py", "modify_source"),
        ("letta/server/rest_api/routers/v1/folders.py", "modify_folder"),
        ("letta/server/rest_api/routers/v1/archives.py", "modify_archive"),
    ],
    ids=["source", "folder", "archive"],
)
def test_update_routes_pass_the_handle_to_the_repair(rel, name):
    fn = _function(rel, name)
    calls = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "embedding_config_for_update"
    ]
    assert calls, f"{rel}:{name} has no embedding repair"
    assert any(".embedding" in ast.unparse(a) and "embedding_config" not in ast.unparse(a) for a in calls[0].args)


def test_archive_update_stores_the_repaired_config():
    src = ast.unparse(_function("letta/services/archive_manager.py", "update_archive_async"))
    assert "archive.embedding_config = embedding_config" in src


@pytest.mark.parametrize(
    "module,cls",
    [
        ("letta.schemas.source", "SourceUpdate"),
        ("letta.schemas.folder", "FolderUpdate"),
        ("letta.server.rest_api.routers.v1.archives", "ArchiveUpdateRequest"),
    ],
)
def test_update_schemas_accept_an_embedding_handle(module, cls):
    tree = ast.parse((REPO / (module.replace(".", "/") + ".py")).read_text())
    (node,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
    fields = {t.target.id for t in node.body if isinstance(t, ast.AnnAssign) and isinstance(t.target, ast.Name)}
    assert "embedding" in fields
