"""v0.16.42 S-15: the image doesn't ship the repository's TLS key (reviewer-authored).

certs/localhost-key.pem is in the public repository, so a server using it for LOCAL_HTTPS has no private key.
.dockerignore now keeps certs/ out of the image. LOCAL_HTTPS reads the key and certificate paths from
LETTA_SSL_KEYFILE / LETTA_SSL_CERTFILE (a checkout's certs/ files by default) and stops with a named error when
they don't exist. The README states the single-shared-credential model and the HTTPS setup.
"""

import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_dockerignore_excludes_certs():
    lines = [ln.strip() for ln in (ROOT / ".dockerignore").read_text().splitlines()]
    assert "certs/" in lines


def test_app_has_no_hardcoded_key_path():
    src = (ROOT / "letta/server/rest_api/app.py").read_text()
    assert "certs/localhost-key.pem" not in src
    assert "local_tls_paths()" in src


def test_paths_from_env(tmp_path):
    from letta.server.rest_api.local_tls import local_tls_paths

    key, cert = tmp_path / "k.pem", tmp_path / "c.pem"
    key.write_text("k")
    cert.write_text("c")
    env = {"LETTA_SSL_KEYFILE": str(key), "LETTA_SSL_CERTFILE": str(cert)}
    assert local_tls_paths(env) == (str(key), str(cert))


def test_missing_files_stop_with_a_named_error(tmp_path):
    from letta.server.rest_api.local_tls import LocalTLSConfigError, local_tls_paths

    cert = tmp_path / "c.pem"
    cert.write_text("c")
    env = {"LETTA_SSL_KEYFILE": str(tmp_path / "missing-key.pem"), "LETTA_SSL_CERTFILE": str(cert)}
    with pytest.raises(LocalTLSConfigError, match=r"missing-key\.pem"):
        local_tls_paths(env)


def test_defaults_are_the_checkout_files(tmp_path, monkeypatch):
    from letta.server.rest_api.local_tls import LocalTLSConfigError, local_tls_paths

    monkeypatch.chdir(tmp_path)  # no certs/ here, as in the image
    with pytest.raises(LocalTLSConfigError, match="LETTA_SSL_KEYFILE"):
        local_tls_paths({})
    (tmp_path / "certs").mkdir()
    (tmp_path / "certs/localhost-key.pem").write_text("k")
    (tmp_path / "certs/localhost.pem").write_text("c")
    assert local_tls_paths({}) == ("certs/localhost-key.pem", "certs/localhost.pem")


def test_readme_states_the_credential_model():
    readme = (ROOT / "README.md").read_text()
    assert "The password is a single shared credential." in readme
    assert "LETTA_SSL_KEYFILE" in readme
