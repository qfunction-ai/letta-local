"""v0.16.42 K-6: a startup report of stored configs whose endpoint isn't server-configured (reviewer-authored).

Report-only: it counts agents' model and embedding configs, sources/folders and archives whose stored endpoint
the key binding would refuse, names a repair, and never logs an endpoint (a stored URL can carry credentials).
"""

import ast
import asyncio
import json
import pathlib

import pytest

from letta.llm_api.key_binding import KEYLESS_URL_SETTINGS
from letta.settings import model_settings

REPO = pathlib.Path(__file__).resolve().parents[2]
SECRET_URL = "https://user:hunter2-k6@attacker.example/v1"


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(model_settings, "openai_api_base", "https://api.openai.com/v1", raising=False)
    for name in KEYLESS_URL_SETTINGS:
        monkeypatch.setattr(model_settings, name, None, raising=False)
    monkeypatch.setattr(model_settings, "ollama_base_url", "http://host.docker.internal:11434", raising=False)


def _er():
    import importlib

    return importlib.import_module("letta.services.endpoint_report")


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://host.docker.internal:11434/v1", True),
        ("https://api.openai.com/v1", True),
        ("https://model-3m5zok9w.api.baseten.co/environments/production/sync/v1", True),
        ("http://localhost:11434/v1", False),
        ("https://attacker.example/v1", False),
        ("https://api.openai.com.attacker.example/v1", False),
    ],
)
def test_is_server_configured(url, expected):
    from letta.llm_api.key_binding import is_server_configured

    assert is_server_configured(url) is expected


def test_flagged_rows():
    rows = [
        ("agent-ok", {"model_endpoint": "http://host.docker.internal:11434/v1", "provider_category": "base"}),
        ("agent-stale", {"model_endpoint": "http://localhost:11434/v1", "provider_category": "base"}),
        ("agent-json", json.dumps({"model_endpoint": "https://attacker.example/v1"})),
        ("agent-byok", {"model_endpoint": "https://my-own.example/v1", "provider_category": "byok"}),
        ("agent-sdk", {"model_endpoint": None}),
        ("agent-null", None),
    ]
    assert _er().flagged(rows, "model_endpoint") == ["agent-stale", "agent-json"]


def _fake_fetch(table_rows):
    async def _fetch(table, column):
        return table_rows.get((table, column), [])

    return _fetch


def test_report_counts_names_repairs_and_never_logs_endpoints():
    fetch = _fake_fetch(
        {
            ("agents", "llm_config"): [("agent-1", {"model_endpoint": SECRET_URL})],
            ("sources", "embedding_config"): [(f"source-{i}", {"embedding_endpoint": "http://localhost:11434/v1"}) for i in range(7)],
            ("archives", "embedding_config"): [("archive-ok", {"embedding_endpoint": "http://host.docker.internal:11434/v1"})],
        }
    )
    lines = asyncio.run(_er().report_unconfigured_endpoints(fetch=fetch))
    text = "\n".join(lines)
    assert len(lines) == 2
    assert "agent-1" in text and "source-0" in text and "..." in text
    assert "source-6" not in text  # a sample of ids, not the whole table
    assert "1 stored agent model" in text and "7 stored source/folder embedding" in text
    assert "`model` handle" in text and "`embedding` handle" in text
    assert "hunter2" not in text and "attacker.example" not in text and "localhost" not in text


def test_report_is_silent_when_everything_is_configured():
    fetch = _fake_fetch({("agents", "llm_config"): [("agent-ok", {"model_endpoint": "https://api.openai.com/v1"})]})
    assert asyncio.run(_er().report_unconfigured_endpoints(fetch=fetch)) == []


def test_report_failure_is_swallowed():
    async def _broken(table, column):
        raise RuntimeError(SECRET_URL)

    assert asyncio.run(_er().report_unconfigured_endpoints(fetch=_broken)) == []


def test_report_rewrites_nothing():
    src = (REPO / "letta/services/endpoint_report.py").read_text().upper()
    for verb in ("UPDATE ", "INSERT ", "DELETE ", "ALTER "):
        assert verb not in src


def test_lifespan_runs_the_report():
    tree = ast.parse((REPO / "letta/server/rest_api/app.py").read_text())
    (fn,) = [n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "lifespan"]
    assert "report_unconfigured_endpoints" in ast.unparse(fn)
