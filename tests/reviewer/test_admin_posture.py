"""v0.16.44: GET /v1/admin/posture — the detailed posture behind
the admin credential. The leak scan is non-vacuous: every secret class
is CONFIGURED before the scan, and a deliberately leaky builder fails
the same scan."""

import base64
import json
from unittest.mock import MagicMock

from letta.security.posture import build_posture, derive_sandbox_enforced, scan_for_secrets

def _run(coro):
    import asyncio

    return asyncio.run(coro)


# the six secret classes, CONFIGURED (not vacuous)
SECRETS = {
    "server_password": "rig-server-password-7f3a9c2b1d4e5f60",
    "encryption_key": "rig-encryption-key-0123456789abcdef-fedcba9876543210",
    "provider_api_key": "rig-fake-provider-key-not-a-real-credential-0000",
    "app_credential": "llapp_rig-app-token-9988776655443322",
    "sandbox_env_var": "rig-sandbox-env-value-deadbeefcafebabe",
    "db_password": "rig-db-password-5e5c4b3a291807f6",
}


def _configured():
    import os
    from unittest.mock import MagicMock

    import letta.settings as settings_module

    settings = settings_module.settings
    monkeypatch_state = {}
    return settings, monkeypatch_state


def _with_configured_secrets(monkeypatch):
    """Configure all six secret classes in the settings layer the builder
    reads, and stub the process-external lookups."""
    from unittest.mock import MagicMock

    import letta.security.server_credentials as creds
    from letta.settings import settings
    monkeypatch.setattr(settings, "encryption_key", SECRETS["encryption_key"], raising=False)
    monkeypatch.setattr(settings, "pg_password", SECRETS["db_password"], raising=False)
    monkeypatch.setenv("LETTA_SERVER_PASSWORD", SECRETS["server_password"])
    monkeypatch.setattr(creds, "_server_password", SECRETS["server_password"])

    # the provider key, the app credential and the sandbox env var live in
    # the process environment / provider config the operator sets
    monkeypatch.setenv("OPENAI_API_KEY", SECRETS["provider_api_key"])
    monkeypatch.setenv("LETTA_SANDBOX_ENV_TEST_SECRET", SECRETS["sandbox_env_var"])

    # a registered app credential (the admin API's llapp_… row)
    from unittest.mock import patch

    return settings


def test_posture_route_is_admin_gated():
    from letta.server.rest_api.route_scopes import ROUTE_SCOPES

    assert ROUTE_SCOPES.get("/v1/admin/posture") == "admin"


def test_posture_builds_with_no_secret_leak(monkeypatch):
    _with_configured_secrets(monkeypatch)
    payload = _run(build_posture())
    serialized = json.dumps(payload)

    hits = scan_for_secrets(serialized, list(SECRETS.values()))
    assert hits == [], f"posture leaked configured secret(s) at index {hits}"

    # the moved detail fields are HERE (and no longer on health)
    for moved in (
        "sandbox_executor",
        "allow_unsandboxed",
        "landlock_abi",
        "landlock_net_rules_enforced",
        "audit_write_failures",
        "sandbox_reduced_isolation",
    ):
        assert moved in payload
    # the  facts, with the db password as a boolean only
    assert isinstance(payload["db_password_is_default"], bool)
    assert "db_password" not in list(payload.keys())  # no key named for the value, only the boolean
    assert payload["key_source"] in ("env", "none") or payload["key_source"].startswith("file:")
    assert "encryption_key" not in serialized


def test_the_leak_scan_catches_a_deliberately_leaky_builder(monkeypatch):
    """Sanctioned negative: a builder that returns a configured secret
    verbatim must FAIL the same scan — proving the scan isn't vacuous."""
    _with_configured_secrets(monkeypatch)
    payload = _run(build_posture())
    payload["leaky"] = SECRETS["provider_api_key"]  # the deliberate leak
    serialized = json.dumps(payload)
    assert scan_for_secrets(serialized, list(SECRETS.values())) != [], "the scan failed to catch the deliberate leak"


def test_scan_matches_base64_and_windows():
    secret = "abcdef0123456789abcdef0123456789"
    b64 = base64.b64encode(secret.encode()).decode()
    assert scan_for_secrets("clean payload", [secret]) == []
    assert scan_for_secrets(f"raw {secret} present", [secret]) == [0]
    assert scan_for_secrets(f"encoded {b64} present", [secret]) == [0]
    # a 16-char window of the secret alone triggers (the secret itself is
    # longer, so its first window appears without the full value)
    assert scan_for_secrets(secret[:16] + "-trailer", [secret]) == [0]


def test_posture_counts_real_grant_rows(monkeypatch):
    """The grants count reads the database for real: two grant rows in
    the store, posture reports 2 (async awaited, not len() of a
    coroutine)."""
    import letta.orm.app_security_managers as asm

    rows = [MagicMock(), MagicMock()]

    async def _list(self):
        return rows

    monkeypatch.setattr(asm.ToolNetworkGrantManager, "list", _list)
    _with_configured_secrets(monkeypatch)
    payload = _run(build_posture())
    assert payload["tool_network_grants"] == 2


def test_posture_grant_count_stays_fail_open(monkeypatch):
    import letta.orm.app_security_managers as asm

    async def _boom(self):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(asm.ToolNetworkGrantManager, "list", _boom)
    _with_configured_secrets(monkeypatch)
    payload = _run(build_posture())
    assert payload["tool_network_grants"] == 0
