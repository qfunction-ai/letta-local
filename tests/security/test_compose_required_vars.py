"""v0.16.44: compose requires both LETTA_PG_PASSWORD and
LETTA_ENCRYPTION_KEY (${VAR:?…} guards naming the README), and no
password default remains anywhere in compose.yaml."""

from pathlib import Path

import yaml

COMPOSE = Path("compose.yaml")


def _parsed():
    return yaml.safe_load(COMPOSE.read_text())


def test_both_required_guards_present_with_readme_messages():
    text = COMPOSE.read_text()
    assert text.count("LETTA_PG_PASSWORD:?") == 2, "the DB password must be required both for POSTGRES_PASSWORD and in the composed URI"
    assert text.count("LETTA_ENCRYPTION_KEY:?") == 1, "the encryption key must be required for the server"
    assert text.count('README section "Keys and passwords"') == 3, "both guards name the same README section"


def test_no_password_default_remains():
    text = COMPOSE.read_text()
    assert "LETTA_PG_PASSWORD:-" not in text, "the old default password fallback must be gone (the URI included)"
    parsed = _parsed()
    db_env = parsed["services"]["letta_db"]["environment"]
    assert any(str(x).startswith("POSTGRES_PASSWORD=") and "LETTA_PG_PASSWORD:?" in str(x) for x in db_env)


def test_the_uri_composes_the_required_password():
    parsed = _parsed()
    server_env = parsed["services"]["letta_server"]["environment"]
    uri_entry = next(x for x in server_env if str(x).startswith("LETTA_PG_URI="))
    assert "LETTA_PG_PASSWORD:?" in str(uri_entry)
    assert "${LETTA_PG_PASSWORD:-" not in str(uri_entry)


def test_the_server_reads_the_encryption_key():
    parsed = _parsed()
    server_env = parsed["services"]["letta_server"]["environment"]
    assert any(str(x).startswith("LETTA_ENCRYPTION_KEY=") and "LETTA_ENCRYPTION_KEY:?" in str(x) for x in server_env)


def test_the_agents_files_are_on_a_volume():
    parsed = _parsed()
    assert "letta_data:/data/letta" in parsed["services"]["letta_server"]["volumes"]
    assert "letta_data" in parsed["volumes"]
