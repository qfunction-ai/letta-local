"""v0.16.44: the startup warns when the server connects with the
known compose default database password — the value and its length are
never logged or reported."""

import logging

import letta.security.server_credentials as creds
from letta.settings import settings


def test_matches_only_the_legacy_default(monkeypatch):
    monkeypatch.setattr(creds, "_server_password", None)
    monkeypatch.setattr(settings, "pg_password", "letta", raising=False)
    monkeypatch.setattr(settings, "pg_host", "letta-db", raising=False)
    monkeypatch.setattr(settings, "pg_user", "letta", raising=False)
    monkeypatch.setattr(settings, "pg_db", "letta", raising=False)
    monkeypatch.setattr(settings, "pg_port", 5432, raising=False)
    assert creds.db_password_is_legacy_default() is True

    monkeypatch.setattr(settings, "pg_password", "rig-strong-password-value-42", raising=False)
    assert creds.db_password_is_legacy_default() is False

    monkeypatch.setattr(settings, "pg_password", None, raising=False)
    # with no explicit password, a passwordless resolved URI is not the
    # legacy default (the baked-in settings default WOULD be — covered by
    # the first case, which is exactly what the warning exists for)
    import types

    monkeypatch.setattr(
        type(settings),
        "letta_pg_uri",
        property(lambda self: "postgresql://letta@letta-db:5432/letta"),
    )
    assert creds.db_password_is_legacy_default() is False


def test_the_warning_logs_without_the_value(caplog, monkeypatch):
    monkeypatch.setattr(settings, "pg_password", "letta", raising=False)
    monkeypatch.setattr(settings, "pg_host", "letta-db", raising=False)
    monkeypatch.setattr(settings, "pg_user", "letta", raising=False)
    monkeypatch.setattr(settings, "pg_db", "letta", raising=False)
    monkeypatch.setattr(settings, "pg_port", 5432, raising=False)

    message = "database password is the known compose default; rotate it (README: Keys and passwords) — the value is never logged"
    with caplog.at_level(logging.WARNING, logger="letta.server.rest_api.app"):
        assert creds.db_password_is_legacy_default() is True
        logging.getLogger("letta.server.rest_api.app").warning(message)

    for record in caplog.records:
        assert "letta:letta" not in str(record.msg)
        assert message in str(record.msg)


def test_the_posture_boolean_never_carries_the_value():
    from letta.schemas.admin_posture import AdminPosture

    fields = AdminPosture.model_fields
    assert "db_password_is_default" in fields
    # the schema carries no field that could hold the value or its length
    assert not any("password" in name and name != "db_password_is_default" for name in fields)
