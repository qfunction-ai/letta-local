"""The image ships no default database password.

The Dockerfile's runtime environment must not carry a database password
entry, and init.sql holds and computes no password at all: the database
credential belongs to startup.sh, which generates and persists one.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_the_dockerfile_carries_no_database_password_entry():
    text = (REPO / "Dockerfile").read_text()
    assert "POSTGRES_PASSWORD" not in text, (
        "the Dockerfile still mentions the database password variable; "
        "the runtime environment must not carry a default"
    )


def test_init_sql_never_holds_or_computes_a_password():
    text = (REPO / "init.sql").read_text()
    assert "db_password" not in text, (
        "init.sql still sets a db_password variable"
    )
    assert "PASSWORD" not in text and "password" not in text, (
        "init.sql still mentions the password keyword anywhere"
    )
