import pathlib


def _dockerfile_text() -> str:
    repo = pathlib.Path(__file__).resolve().parents[2]
    return (repo / "Dockerfile").read_text()


def test_the_build_check_runs_against_a_throwaway_dir_and_removes_it():
    text = _dockerfile_text()
    assert 'LETTA_DIR=/tmp/build-check /app/.venv/bin/python -c "import letta"' in text, (
        "the build-time import must not write the operator's default LETTA_DIR"
    )
    assert "rm -rf /tmp/build-check" in text, "the throwaway dir is removed in the same RUN"


def test_the_build_fails_if_root_letta_exists_afterwards():
    text = _dockerfile_text()
    assert "test ! -e /root/.letta" in text, "the build must fail when /root/.letta exists"


def test_no_env_letta_dir_is_baked_into_the_image():
    lines = _dockerfile_text().splitlines()
    baked = [ln for ln in lines if ln.strip().startswith("ENV LETTA_DIR")]
    assert not baked, f"a baked LETTA_DIR would hide real pre-.41 volumes from the runtime banner: {baked}"
