"""The secrets CLI keys off the same resolver as the server.

The reencrypt command used to test only the LETTA_ENCRYPTION_KEY environment
field, so the documented maintenance recovery (`docker exec … letta secrets
reencrypt`) failed in the keyless-generated-key deployment where startup.sh
writes the key to `keys/encryption_key` and nothing is in the environment —
while the server and the deployment preflight, which use
`settings.resolved_encryption_key()`, accepted the very same key. Both CLI
gates now resolve like the server does: environment, then
LETTA_ENCRYPTION_KEY_FILE, then the managed key file.
"""

import pytest

KEY = "b8-file-key-not-a-secret-0123456789abcdef"


@pytest.fixture
def managed_key_dir(tmp_path, monkeypatch):
    """A temp LETTA_DIR with the managed key file; the env key unset."""
    import letta.constants as constants

    (tmp_path / "keys").mkdir()
    (tmp_path / "keys" / "encryption_key").write_text(KEY)
    monkeypatch.setattr(constants, "LETTA_DIR", str(tmp_path))
    monkeypatch.delenv("LETTA_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("LETTA_ENCRYPTION_KEY_FILE", raising=False)
    return tmp_path


def _fake_db(monkeypatch, module):
    """The same shape the CAS tests fake: db_registry.async_session() yields
    a session whose execute answers the scan's statements with empty tables."""
    import contextlib
    import re

    import sqlalchemy

    class _Result:
        rowcount = 0

        def all(self):
            return []

        def one(self):
            raise AssertionError("no single row was expected")

        def scalar_one_or_none(self):
            return None

    class _Ctx:
        async def __aenter__(self):
            return _Session()

        async def __aexit__(self, *a):
            return False

    class _Session:
        def begin(self):
            return _Ctx()

        async def execute(self, sql, p=None):
            m = re.fullmatch(
                r"SELECT id, (\w+)(?:, (\w+))? FROM (\w+) WHERE (\w+) IS NOT NULL(?: AND CAST\((\w+)\) AS TEXT\) <> 'null')?",
                str(sql),
            )
            if m:
                return _Result()
            if re.fullmatch(r"SELECT COUNT\(\*\) FROM (\w+) WHERE .*", str(sql)):
                return _Result([(0,)])
            return _Result()

        async def commit(self):
            return None

        async def close(self):
            return None

    class _Reg:
        @staticmethod
        def async_session():
            return _Ctx()

    monkeypatch.setattr(sqlalchemy, "text", lambda s: s, raising=False)
    monkeypatch.setattr(module, "db_registry", _Reg)


def test_the_reencrypt_guard_accepts_the_managed_key_file(managed_key_dir, monkeypatch):
    from typer.testing import CliRunner

    import letta.cli.secrets_cli as secrets_cli
    from letta.settings import settings

    monkeypatch.setattr(settings, "encryption_key", None)
    _fake_db(monkeypatch, secrets_cli)

    runner = CliRunner()
    result = runner.invoke(secrets_cli.secrets_app, [])
    assert result.exit_code == 0, (
        "the reencrypt dry run must accept the managed key file "
        f"(exit {result.exit_code}; output: {result.output[:400]})"
    )
    assert "scan:" in result.output


def test_the_reencrypt_guard_still_refuses_without_any_key(managed_key_dir, monkeypatch):
    from typer.testing import CliRunner

    import letta.cli.secrets_cli as secrets_cli
    from letta.settings import settings

    monkeypatch.setattr(settings, "encryption_key", None)
    (managed_key_dir / "keys" / "encryption_key").unlink()
    _fake_db(monkeypatch, secrets_cli)

    runner = CliRunner()
    result = runner.invoke(secrets_cli.secrets_app, [])
    assert result.exit_code != 0
    assert "No encryption key configured" in result.output


def test_the_report_gate_accepts_the_managed_key_file(managed_key_dir, monkeypatch):
    import letta.cli.secrets_cli as secrets_cli
    from letta.settings import settings

    monkeypatch.setattr(settings, "encryption_key", None)
    _fake_db(monkeypatch, secrets_cli)
    # the report gate used to return early on the env-only check, skipping
    # the count entirely; with the resolver it counts (zero rows here)
    secrets_cli.report_unmarked_secret_rows()


def test_the_guards_read_the_resolver_not_the_env_field():
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2] / "letta/cli/secrets_cli.py").read_text()
    assert src.count('getattr(settings, "encryption_key", None)') == 0, (
        "no CLI gate may read the env-only field; the resolver is the single source"
    )
    assert "settings.resolved_encryption_key()" in src
