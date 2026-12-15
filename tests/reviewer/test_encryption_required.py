"""v0.16.44: encryption is required by default.

- `require_encryption` defaults to true; `allow_plaintext_secrets`
  (LETTA_ALLOW_PLAINTEXT_SECRETS) is the only opt-out. An explicit
  LETTA_REQUIRE_ENCRYPTION=false warns that it no longer disables the
  requirement, and changes nothing.
- Secret.from_plaintext / from_plaintext_async / from_plaintexts_async
  raise (naming LETTA_ENCRYPTION_KEY and the opt-out) when no key resolves
  and the opt-out is not set; with the opt-out the old plaintext fallback
  and its warning stay.
- check_encryption_at_startup refuses without a key (secure or not,
  naming the key settings and the opt-out), and refuses the opt-out on a
  database that already carries the preflight's encryption_key_check row.

No database needed except where stated (the opt-out-on-encrypted cases
live in test_deployment_preflight.py, next to the database fixture).
"""

import logging

import pytest

from letta.schemas.secret import Secret
from letta.settings import settings


def _no_key_anywhere(monkeypatch, tmp_path):
    """No key resolves: the settings field is None and the managed
    <letta_dir>/keys/encryption_key location is pointed at an empty temp
    dir (so it can never leak in), while resolution itself keeps working
    (it returns (None, "none"))."""
    import letta.constants as letta_constants

    monkeypatch.setattr(settings, "encryption_key", None)
    monkeypatch.setattr(settings, "encryption_key_file", None)
    monkeypatch.setattr(letta_constants, "LETTA_DIR", str(tmp_path))


@pytest.fixture
def no_key_anywhere(monkeypatch, tmp_path):
    _no_key_anywhere(monkeypatch, tmp_path)


def _isolate_startup_check(monkeypatch, caplog, tmp_path):
    from letta.security import server_credentials

    _no_key_anywhere(monkeypatch, tmp_path)
    caplog.set_level(logging.INFO, logger="letta.security.server_credentials")
    return server_credentials.check_encryption_at_startup


# ---- the three constructors ----


def test_from_plaintext_raises_without_a_key(no_key_anywhere):
    with pytest.raises(ValueError) as excinfo:
        Secret.from_plaintext("some-credential-value")
    assert "LETTA_ENCRYPTION_KEY" in str(excinfo.value)
    assert "LETTA_ALLOW_PLAINTEXT_SECRETS" in str(excinfo.value)


def test_a_broken_key_source_makes_the_constructors_raise(monkeypatch, tmp_path):
    """A resolution error (differing env/file keys) raises even WITH the
    opt-out: a broken key source must never fall through to plaintext."""
    import letta.constants as letta_constants

    monkeypatch.setattr(settings, "encryption_key", "test-key-abcdefghijklmnopqrstuvwxyz")
    other = tmp_path / "other-key"
    other.write_text("a-different-key-abcdefghijklmnopqrstuvwxyz")
    monkeypatch.setattr(settings, "encryption_key_file", str(other))
    monkeypatch.setattr(letta_constants, "LETTA_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "allow_plaintext_secrets", True)
    with pytest.raises(ValueError) as excinfo:
        Secret.from_plaintext("some-credential-value")
    assert "different encryption keys" in str(excinfo.value)


async def test_from_plaintext_async_raises_without_a_key(no_key_anywhere):
    with pytest.raises(ValueError) as excinfo:
        await Secret.from_plaintext_async("some-credential-value")
    assert "LETTA_ENCRYPTION_KEY" in str(excinfo.value)
    assert "LETTA_ALLOW_PLAINTEXT_SECRETS" in str(excinfo.value)


async def test_from_plaintexts_async_raises_without_a_key(no_key_anywhere):
    with pytest.raises(ValueError) as excinfo:
        await Secret.from_plaintexts_async({"a": "value-a", "b": "value-b"})
    assert "LETTA_ENCRYPTION_KEY" in str(excinfo.value)
    assert "LETTA_ALLOW_PLAINTEXT_SECRETS" in str(excinfo.value)


def test_with_the_opt_out_the_plaintext_fallback_stays(no_key_anywhere, caplog, monkeypatch):
    """The opt-out is the only way to keep the old behavior: the value is
    stored as plaintext and the fallback warns."""
    monkeypatch.setattr(settings, "allow_plaintext_secrets", True)
    with caplog.at_level(logging.WARNING, logger="letta.schemas.secret"):
        secret = Secret.from_plaintext("some-credential-value")
    assert secret.encrypted_value == "some-credential-value"
    assert any("No encryption key configured" in rec.getMessage() for rec in caplog.records)


def test_none_still_constructs_without_a_key(no_key_anywhere):
    """A None value is not a plaintext write — it never needed the check."""
    secret = Secret.from_plaintext(None)
    assert secret.is_empty()


# ---- the startup check ----


def test_startup_refuses_without_a_key_when_secure(monkeypatch, caplog, tmp_path):
    check = _isolate_startup_check(monkeypatch, caplog, tmp_path)
    with pytest.raises(RuntimeError) as excinfo:
        check(secure=True)
    message = str(excinfo.value)
    assert "LETTA_ENCRYPTION_KEY" in message
    assert "LETTA_ENCRYPTION_KEY_FILE" in message
    assert "LETTA_ALLOW_PLAINTEXT_SECRETS" in message


def test_startup_refuses_without_a_key_even_insecure(monkeypatch, caplog, tmp_path):
    check = _isolate_startup_check(monkeypatch, caplog, tmp_path)
    with pytest.raises(RuntimeError):
        check(secure=False)


def test_the_opt_out_works_and_logs(monkeypatch, caplog, tmp_path):
    check = _isolate_startup_check(monkeypatch, caplog, tmp_path)
    monkeypatch.setattr(settings, "allow_plaintext_secrets", True)
    check(secure=True)  # must not raise
    check(secure=False)
    assert any("PLAINTEXT" in rec.getMessage() and "LETTA_ALLOW_PLAINTEXT_SECRETS" in rec.getMessage() for rec in caplog.records)


def test_the_legacy_false_only_setting_warns_and_still_refuses(monkeypatch, caplog, tmp_path):
    """An explicit LETTA_REQUIRE_ENCRYPTION=false (the old default-off) no
    longer disables the requirement: one WARNING, then the refusal."""
    check = _isolate_startup_check(monkeypatch, caplog, tmp_path)
    monkeypatch.setenv("LETTA_REQUIRE_ENCRYPTION", "false")
    with pytest.raises(RuntimeError):
        check(secure=True)
    assert any("no longer disables" in rec.getMessage() for rec in caplog.records)


async def test_the_check_inside_a_running_loop_defers_to_the_lifespan(monkeypatch, caplog, tmp_path):
    """asyncio.run is unavailable inside a running loop: the opt-out's
    database check must not fail open there — it defers to the server
    lifespan (verify_key_check_async), which refuses the same way."""
    check = _isolate_startup_check(monkeypatch, caplog, tmp_path)
    monkeypatch.setattr(settings, "allow_plaintext_secrets", True)
    check(secure=True)  # must not raise, and must say it deferred
    assert any("deferred to the server lifespan" in rec.getMessage() for rec in caplog.records)


def test_a_broken_key_source_refuses_startup(monkeypatch, caplog, tmp_path):
    """Differing env/file keys (a resolution error) refuse the start,
    naming the exception class — never a value — opt-out or not."""
    check = _isolate_startup_check(monkeypatch, caplog, tmp_path)
    key_file = tmp_path / "other-key"
    key_file.write_text("a-different-key-abcdefghijklmnopqrstuvwxyz")
    monkeypatch.setattr(settings, "encryption_key", "test-key-abcdefghijklmnopqrstuvwxyz")
    monkeypatch.setattr(settings, "encryption_key_file", str(key_file))
    monkeypatch.setattr(settings, "allow_plaintext_secrets", True)
    with pytest.raises(RuntimeError) as excinfo:
        check(secure=True)
    assert "ValueError" in str(excinfo.value)
    assert "abcdefghijklmnopqrstuvwxyz" not in str(excinfo.value)  # no key material (either key)


def test_with_a_key_the_startup_check_is_quiet(monkeypatch, caplog):
    monkeypatch.setattr(settings, "encryption_key", "test-key-abcdefghijklmnopqrstuvwxyz")
    monkeypatch.setenv("LETTA_REQUIRE_ENCRYPTION", "false")
    from letta.security import server_credentials

    caplog.set_level(logging.WARNING, logger="letta.security.server_credentials")
    server_credentials.check_encryption_at_startup(secure=True)  # must not raise or warn
    assert caplog.records == []


# ---- the consumer notice ----


def test_the_notice_section_names_the_variable_and_the_opt_out():
    import pathlib

    notice = (pathlib.Path(__file__).resolve().parents[2] / "plans" / "V016_44_CONSUMER_NOTICE.md").read_text()
    assert "LETTA_ENCRYPTION_KEY" in notice
    assert "LETTA_ALLOW_PLAINTEXT_SECRETS" in notice
    # who is affected: compose and external-DB users; the /data volume needs no change
    assert "/data" in notice
    assert "external-database" in notice
    # the opt-out is refused on an encrypted database
    assert "this database is encrypted; the plaintext opt-out cannot be used on it" in notice
    # rolling back needs the key file's contents
    assert "v0.16.43" in notice
