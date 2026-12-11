import os  # noqa: E402

import pytest

KEY = "c8-default-key-not-a-secret-0123456789abcdef"


def _resolver_globals():
    """The module globals the resolver functions actually read — reached
    through the function object, because the name letta.settings resolves
    to the Settings instance in sys.modules."""
    from letta.settings import settings

    return settings.resolved_encryption_key.__globals__


@pytest.fixture
def no_env_home_empty(tmp_path, monkeypatch):
    """LETTA_DIR unset everywhere; HOME points at an empty dir so ~/.letta
    holds nothing; the image's data directory patched to a temp path."""
    import letta.constants as constants

    home = tmp_path / "home"
    home.mkdir()
    data = tmp_path / "data"
    (data / "keys").mkdir(parents=True)
    from letta.settings import settings as _settings

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("LETTA_DIR", raising=False)
    monkeypatch.delenv("LETTA_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("LETTA_ENCRYPTION_KEY_FILE", raising=False)
    # the suite's conftest seeds the env var into the Settings instance at
    # creation; the default-container tests need no environment key at all
    monkeypatch.setattr(_settings, "encryption_key", None)
    monkeypatch.setattr(constants, "LETTA_DIR", os.path.join(str(home), ".letta"))
    monkeypatch.setitem(_resolver_globals(), "_IMAGE_DATA_DIR", str(data))
    return {"home": home, "data": data}


def test_the_resolver_finds_the_key_in_the_image_data_dir(no_env_home_empty):
    """The docker exec'd CLI has no LETTA_DIR: the managed-file lookup must
    also consult the image's /data/letta, the same choice startup.sh makes."""
    from letta.settings import settings

    (no_env_home_empty["data"] / "keys" / "encryption_key").write_text(KEY)
    path = settings.encryption_file_path()
    assert path == str(no_env_home_empty["data"] / "keys" / "encryption_key"), (
        "the resolver must check the image data directory when LETTA_DIR is unset"
    )
    key, source = settings.resolved_encryption_key()
    assert key == KEY and source.startswith("file:")


def test_an_explicit_letta_dir_is_never_widened(no_env_home_empty, monkeypatch):
    """With LETTA_DIR set, the resolver consults exactly that path — a
    stray key in /data/letta must not leak into an explicitly configured
    deployment."""
    from letta.settings import settings

    (no_env_home_empty["data"] / "keys" / "encryption_key").write_text(KEY)
    monkeypatch.setenv("LETTA_DIR", str(no_env_home_empty["home"]))
    assert settings.encryption_file_path() is None
    _key, source = settings.resolved_encryption_key()
    assert not source.startswith("file"), "the data-dir key must not leak into an explicitly configured deployment"


def test_the_managed_pg_password_walks_the_same_candidates(no_env_home_empty):
    from letta.settings import _read_managed_pg_password

    (no_env_home_empty["data"] / "pg_password").write_text("pw-in-data-dir")
    assert _read_managed_pg_password() == "pw-in-data-dir"
