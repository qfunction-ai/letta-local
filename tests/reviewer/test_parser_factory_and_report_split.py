"""The parser factory honours the provider posture narrowly, never
constructs the parsers outside its own modules, and the startup secret
report (and reencrypt) keep a legacy plaintext copy alive when the
encrypted copy does not verify."""

import asyncio
from unittest.mock import MagicMock

import pytest

from letta.settings import settings


@pytest.fixture(autouse=True)
def _no_mistral_key(monkeypatch):
    monkeypatch.setattr(settings, "mistral_api_key", None, raising=False)


def test_without_a_key_the_local_parser_runs():
    from letta.services.file_processor.parser import build_file_parser
    from letta.services.file_processor.parser.markitdown_parser import MarkitdownFileParser

    parser = build_file_parser()
    assert isinstance(parser, MarkitdownFileParser)


def test_with_a_key_and_mistral_allowed_the_mistral_parser_runs(monkeypatch):
    from letta.services.file_processor.parser import build_file_parser
    from letta.services.file_processor.parser.mistral_parser import MistralFileParser

    monkeypatch.setattr(settings, "mistral_api_key", "configured", raising=False)
    monkeypatch.setenv("LETTA_CLOUD_PROVIDERS", "mistral")
    parser = build_file_parser()
    assert isinstance(parser, MistralFileParser)


def test_with_a_key_but_mistral_disabled_the_local_parser_runs(monkeypatch):
    from letta.services.file_processor.parser import build_file_parser
    from letta.services.file_processor.parser.markitdown_parser import MarkitdownFileParser

    monkeypatch.setattr(settings, "mistral_api_key", "configured", raising=False)
    monkeypatch.delenv("LETTA_CLOUD_PROVIDERS", raising=False)
    parser = build_file_parser()
    assert isinstance(parser, MarkitdownFileParser)


def test_a_non_provider_disabled_error_propagates(monkeypatch):
    from letta.services.file_processor.parser import build_file_parser

    monkeypatch.setattr(settings, "mistral_api_key", "configured", raising=False)
    import letta.llm_api.provider_posture as pp

    def _boom(provider_type, base_url=None, env=None):
        raise RuntimeError("posture bug")

    monkeypatch.setattr(pp, "check_allowed", _boom)
    with pytest.raises(RuntimeError):
        build_file_parser()


def test_the_parsers_are_constructed_only_in_their_own_modules():
    """No inline parser construction anywhere else under letta/."""
    import pathlib

    allowed = {
        "services/file_processor/parser/__init__.py",
        "services/file_processor/parser/markitdown_parser.py",
        "services/file_processor/parser/mistral_parser.py",
    }
    hits = []
    for path in pathlib.Path("letta").rglob("*.py"):
        rel = path.relative_to("letta").as_posix()
        if rel in allowed:
            continue
        text = path.read_text()
        if "MistralFileParser(" in text or "MarkitdownFileParser(" in text:
            hits.append(rel)
    assert hits == [], f"inline parser construction outside the factory modules: {hits}"


# --- the legacy copies: kept when the encrypted value does not verify


def _prepare_db(monkeypatch, tmp_path):
    import importlib
    import pkgutil
    import sys

    from sqlalchemy.ext.asyncio import create_async_engine

    from letta.orm.base import Base
    import letta.server.db as dbmod
    from tests.reviewer.test_cross_org_ids import _FakeRegistry

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/legacy.db", connect_args={"check_same_thread": False})

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(create())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    monkeypatch.setattr(dbmod, "db_registry", fake)

    import letta.services

    for info in pkgutil.iter_modules(letta.services.__path__):
        name = f"letta.services.{info.name}"
        module = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(module, "db_registry"):
            monkeypatch.setattr(module, "db_registry", fake)

    import letta.cli.secrets_cli as secrets_cli

    if hasattr(secrets_cli, "db_registry"):
        monkeypatch.setattr(secrets_cli, "db_registry", fake)
    return fake


async def _seed_provider(fake, provider_id, api_key, api_key_enc):
    from sqlalchemy import text

    async with fake.async_session() as session:
        await session.execute(
            text(
                "INSERT INTO providers (id, name, provider_type, provider_category, api_key, api_key_enc, organization_id) "
                "VALUES (:i, :n, :t, :c, :a, :e, :o)"
            ),
            {"i": provider_id, "n": provider_id, "t": "openai_compatible", "c": "base", "a": api_key, "e": api_key_enc, "o": "org-b"},
        )
        await session.commit()


async def _read_provider(fake, provider_id):
    from sqlalchemy import text

    async with fake.async_session() as session:
        row = (
            await session.execute(text("SELECT api_key, api_key_enc FROM providers WHERE id = :i"), {"i": provider_id})
        ).one()
    return row[0], row[1]


def test_garbage_encrypted_value_keeps_the_legacy_copy(monkeypatch, tmp_path):
    from letta.cli.secrets_cli import _apply_legacy, _legacy_counts

    fake = _prepare_db(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "encryption_key", "test-key", raising=False)

    asyncio.run(_seed_provider(fake, "provider-garbage-01", "the-readable-copy", "not-valid-ciphertext"))

    counts = asyncio.run(_legacy_counts())
    assert counts["kept"] == 1, counts
    changed = asyncio.run(_apply_legacy())
    assert changed is False, "a kept row needs no work"
    legacy, enc = asyncio.run(_read_provider(fake, "provider-garbage-01"))
    assert legacy == "the-readable-copy", f"the legacy copy must stay: {legacy!r}"
    assert enc == "not-valid-ciphertext", "the encrypted column stays untouched"


def test_valid_encrypted_value_clears_the_legacy_copy(monkeypatch, tmp_path):
    from letta.helpers.crypto_utils import CryptoUtils

    from letta.cli.secrets_cli import ENCRYPTION_MARKER, _apply_legacy, _legacy_counts

    fake = _prepare_db(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "encryption_key", "test-key", raising=False)
    good = CryptoUtils.encrypt("the-plaintext")

    asyncio.run(_seed_provider(fake, "provider-valid-02", "the-plaintext", good))

    counts = asyncio.run(_legacy_counts())
    assert counts["clear"] == 1, counts
    asyncio.run(_apply_legacy())
    legacy, enc = asyncio.run(_read_provider(fake, "provider-valid-02"))
    assert legacy in (None, ""), f"the legacy copy must be cleared: {legacy!r}"
    assert enc == good, "the encrypted column is untouched"


def test_legacy_only_row_is_moved(monkeypatch, tmp_path, caplog):
    from letta.cli.secrets_cli import _apply_legacy, _legacy_counts

    fake = _prepare_db(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "encryption_key", "test-key", raising=False)

    asyncio.run(_seed_provider(fake, "provider-legacy-03", "only-copy", None))

    counts = asyncio.run(_legacy_counts())
    assert counts["move"] == 1, counts
    changed = asyncio.run(_apply_legacy())
    assert changed is True
    legacy, enc = asyncio.run(_read_provider(fake, "provider-legacy-03"))
    assert legacy in (None, "")
    assert enc.startswith("enc:v1:"), enc

    # after the run the row is done: the report logs nothing for it
    import logging

    from letta.cli.secrets_cli import report_unmarked_secret_rows

    caplog.clear()
    with caplog.at_level(logging.INFO):
        report_unmarked_secret_rows()
    assert [r.getMessage() for r in caplog.records] == [], [r.getMessage() for r in caplog.records]

    # after the run the row is done: the report's not-yet line is gone
    import logging

    from letta.cli.secrets_cli import report_unmarked_secret_rows

    caplog2 = pytest.LogCaptureFixture  # noqa: F841 (documentation only)
    with caplog.at_level(logging.INFO):
        report_unmarked_secret_rows()
    messages_after = [r.getMessage() for r in caplog.records if "not yet marked-ciphertext" in r.getMessage()]
    assert not any("provider" in m for m in messages_after), messages_after


def test_the_report_prints_kept_and_not_yet(monkeypatch, tmp_path, caplog):
    from letta.cli.secrets_cli import report_unmarked_secret_rows

    fake = _prepare_db(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "encryption_key", "test-key", raising=False)

    asyncio.run(_seed_provider(fake, "provider-garbage-04", "the-readable-copy", "not-valid-ciphertext"))
    asyncio.run(_seed_provider(fake, "provider-plain-05", "plain-copy", None))

    import logging

    with caplog.at_level(logging.INFO):
        report_unmarked_secret_rows()

    messages = [r.getMessage() for r in caplog.records]
    kept = [m for m in messages if "does not verify" in m]
    not_yet = [m for m in messages if "not yet marked-ciphertext" in m]
    assert kept, f"the kept line must be logged: {messages}"
    assert not_yet, f"the not-yet line must be logged: {messages}"
    assert any("1 stored secret value(s)" in m for m in kept), f"count in kept line: {kept}"
    assert any("1 stored secret value(s)" in m for m in not_yet), f"count in not-yet line: {not_yet}"


def test_a_marked_wrong_key_encrypted_value_is_kept_and_not_backlog(monkeypatch, tmp_path, caplog):
    """A kept row whose encrypted copy carries the marker (written under
    another key) is counted once as kept, and the backlog counts only
    the other rows."""
    from letta.helpers.crypto_utils import CryptoUtils
    from letta.cli.secrets_cli import report_unmarked_secret_rows

    fake = _prepare_db(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "encryption_key", "test-key", raising=False)

    # the encrypted copy was written under another key, so it carries the
    # marker but does not verify here
    wrong_key_value = CryptoUtils.encrypt("the-readable-copy", master_key="another-key")
    assert wrong_key_value.startswith("enc:v1:")
    asyncio.run(_seed_provider(fake, "provider-wrongkey-06", "the-readable-copy", wrong_key_value))
    asyncio.run(_seed_provider(fake, "provider-plain-07", "plain-copy", None))

    import logging

    with caplog.at_level(logging.INFO):
        report_unmarked_secret_rows()

    messages = [r.getMessage() for r in caplog.records]
    kept = [m for m in messages if "does not verify" in m]
    not_yet = [m for m in messages if "not yet marked-ciphertext" in m]
    assert kept, f"the kept line must be logged: {messages}"
    assert not_yet, f"the not-yet line must be logged: {messages}"
    assert any("1 stored secret value(s)" in m for m in kept), f"kept count: {kept}"
    assert any("1 stored secret value(s)" in m for m in not_yet), f"backlog count: {not_yet}"


def test_the_preflight_counts_line_splits_the_legacy_buckets():
    """The preflight reports legacy_move, legacy_clear and kept
    separately, and the nothing-to-rewrite decision excludes kept rows
    (the behaviour itself runs in the staging preflight job)."""
    source = open("letta/cli/deployment_cli.py").read()
    assert "legacy_move={legacy['move']}" in source, "the counts line must split the move bucket"
    assert "legacy_clear={legacy['clear']}" in source, "the counts line must split the clear bucket"
    assert "kept={kept_n}" in source, "the counts line must report kept"
    assert 'legacy={legacy_n}' not in source, "the summed legacy form must be gone"
    assert 'kept_n = legacy["kept"]' in source, "kept is its own bucket"
    assert 'legacy_n = legacy["move"] + legacy["clear"]' in source, (
        "the rewrite decision must exclude kept rows"
    )


def test_a_kept_row_excludes_only_its_own_enc_column(monkeypatch, tmp_path, caplog):
    """Kept-ness is per (row, encrypted column): a providers row kept on
    api_key must not hide an unmarked access_key_enc from the backlog."""
    from letta.cli.secrets_cli import report_unmarked_secret_rows
    from letta.helpers.crypto_utils import CryptoUtils

    fake = _prepare_db(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "encryption_key", "test-key", raising=False)

    wrong_key_value = CryptoUtils.encrypt("the-readable-copy", master_key="another-key")
    from sqlalchemy import text

    async def seed():
        async with fake.async_session() as session:
            # kept on api_key: a legacy copy + a marked wrong-key enc;
            # access_key_enc on the SAME row is an unmarked value that
            # still belongs to the backlog
            await session.execute(
                text(
                    "INSERT INTO providers (id, name, provider_type, provider_category, api_key, api_key_enc, "
                    "access_key_enc, organization_id) VALUES (:i, :n, :t, :c, :a, :e, :u, :o)"
                ),
                {
                    "i": "provider-mixed-08",
                    "n": "mixed",
                    "t": "openai_compatible",
                    "c": "base",
                    "a": "the-readable-copy",
                    "e": wrong_key_value,
                    "u": "unmarked-cipher-on-access-key",
                    "o": "org-b",
                },
            )
            await session.commit()

    asyncio.run(seed())

    import logging

    with caplog.at_level(logging.INFO):
        report_unmarked_secret_rows()

    messages = [r.getMessage() for r in caplog.records]
    kept = [m for m in messages if "does not verify" in m]
    not_yet = [m for m in messages if "not yet marked-ciphertext" in m]
    assert kept, f"the kept line must be logged: {messages}"
    assert not_yet, f"the not-yet line must be logged: {messages}"
    assert any("1 stored secret value(s)" in m for m in kept), f"kept count: {kept}"
    assert any("1 stored secret value(s)" in m for m in not_yet), f"backlog count: {not_yet}"
