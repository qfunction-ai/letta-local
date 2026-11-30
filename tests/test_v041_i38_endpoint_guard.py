"""I38-1/I38-2: the endpoint guard — bypass attempts and coverage.

I38-1: prefix startswith is not host validation. These must all raise:
- https://api.deepseek.com.attacker.example/v1 (sibling domain)
- https://api.groq.com/openai@attacker.example/v1 (userinfo trick)
- http:// (scheme downgrade)

I38-2: EVERY client-building method goes through the guard (verified by
counting guard calls per construction site + the loop test).
"""

import pytest

from letta.llm_api.r2s1_endpoint_guard import validate_provider_endpoint


class _Cfg:
    def __init__(self, endpoint):
        self.model_endpoint = endpoint
        self.embedding_endpoint = endpoint


class TestBypassAttempts:
    """I38-1: these attacker URLs must raise, despite prefix matches."""

    @pytest.mark.parametrize("endpoint", [
        "https://api.deepseek.com.attacker.example/v1",       # sibling domain
        "https://api.groq.com/openai@attacker.example/v1",    # userinfo trick
        "http://api.deepseek.com/v1",                          # scheme downgrade
        "https://api.groq.com/openai-evilexample",             # path without segment boundary
        "https://attacker.example/api.groq.com/openai",        # host elsewhere entirely
    ])
    def test_bypass_raises(self, endpoint):
        with pytest.raises(ValueError, match="R2S-1/I38-1"):
            validate_provider_endpoint(_Cfg(endpoint), "deepseek")

    def test_exact_match_passes(self):
        validate_provider_endpoint(_Cfg("https://api.deepseek.com/v1"), "deepseek")

    def test_path_segment_boundary_passes(self):
        validate_provider_endpoint(_Cfg("https://api.groq.com/openai/v1"), "groq")

    def test_server_configured_url_wins(self, monkeypatch):
        """The comparison is against the server's configured base URL
        (operator proxy allowed), not just the constant."""
        # I25 module-purge interplay: import the module FRESH here so the
        # monkeypatch lands on the same module object the call resolves
        # through (a top-level import can predate the letta_dir_env test's
        # sys.modules purge and point at a stale module object).
        import importlib

        from letta.llm_api import r2s1_endpoint_guard as G

        importlib.reload(G)

        def _fake(hint):
            return "https://proxy.internal/groq"

        monkeypatch.setattr(G, "_expected_url", _fake)
        G.validate_provider_endpoint(_Cfg("https://proxy.internal/groq/v1"), "groq")
        with pytest.raises(ValueError):
            G.validate_provider_endpoint(_Cfg("https://api.groq.com/openai"), "groq")


class TestGuardCoverage:
    """I38-2: every client file's construction sites call the guard."""

    def test_guard_call_counts(self):
        expectations = {
            "deepseek_client.py": 3,
            "groq_client.py": 4,      # 3 llm + 1 embedding
            "zai_client.py": 5,       # 3 llm + 1 embedding + 1 sync/async pair overlap
            "fireworks_client.py": 3,
            "minimax_client.py": 1,   # single chokepoint
            "baseten_client.py": 2,
            "openai_client.py": 0,    # I39-1: no fixed base URL — the
            # openai-compatible path is protected by the write-path rebuild
            # (routing validator), not the endpoint guard
        }
        from pathlib import Path
        base = Path(__file__).resolve().parents[1] / "letta" / "llm_api"
        for fname, expected in expectations.items():
            src = (base / fname).read_text()
            count = src.count("validate_provider_endpoint(")
            assert count >= expected, f"{fname}: {count} guard calls, expected >= {expected}"
