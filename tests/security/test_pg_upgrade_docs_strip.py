"""The documented pg15-to-17 marker strip actually strips.

Regression guard (it took three attempts to land a working pattern):
the documented fenced command and the entrypoint's rendered refusal text
are extracted from the committed tree and each is run through bash on a
sample dump carrying both marker lines; only the non-marker lines may
remain.
"""

import re
import subprocess
import uuid
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_SAMPLE = "keep-a\n\\restrict x\nkeep-b\n\\unrestrict y\nkeep-c\n"


def _run_strip(pattern: str, tmp_path: Path) -> str:
    dump = tmp_path / f"dump-{uuid.uuid4().hex[:8]}.sql"
    dump.write_text(_SAMPLE)
    script = tmp_path / f"strip-{uuid.uuid4().hex[:8]}.sh"
    script.write_text(f"grep -vE '{pattern}' '{dump}'")
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_the_documented_strip_command_strips_both_markers(tmp_path):
    """The fenced block's pattern — in single quotes, the doubled
    backslash reaches the regex as one literal backslash."""
    doc = (_REPO / "docs" / "backup-restore.md").read_text()
    m = re.search(r"```bash\n(grep -vE '[^']+' letta-dump\.sql > letta-dump\.clean\.sql)\n```", doc)
    assert m, "the document's strip block is missing"
    command = m.group(1)
    # drop the file names: run the same pattern on the sample
    pattern = re.search(r"grep -vE '([^']+)'", command).group(1)
    out = _run_strip(pattern, tmp_path)
    assert "\\restrict" not in out and "\\unrestrict" not in out, out
    assert "keep-a" in out and "keep-b" in out and "keep-c" in out


def test_the_entrypoint_refusal_renders_a_working_strip(tmp_path):
    """The entrypoint's refusal lives in an unquoted heredoc (it needs
    ${BIN_MAJOR}); rendered the way bash renders it — the variables
    expanded and backslash-backslash collapsed — its strip pattern must
    strip both markers."""
    source = (_REPO / "letta-entrypoint.sh").read_text()
    start = source.index("cat >&2 <<EOF") + len("cat >&2 <<EOF")
    end = source.index("\nEOF", start)
    block = source[start:end]
    for var, val in (("BIN_MAJOR", "15"), ("DATA_MAJOR", "15"), ("PGDATA_DIR", "/var/lib/postgresql/data")):
        block = block.replace("${" + var + "}", val)
    block = block.replace("\\\\", "\\")  # the unquoted-heredoc rule
    m = re.search(r"grep -vE '([^']+)'", block)
    assert m, "the refusal text carries no strip command"
    out = _run_strip(m.group(1), tmp_path)
    assert "\\restrict" not in out and "\\unrestrict" not in out, out
    assert "keep-a" in out and "keep-b" in out and "keep-c" in out


def test_the_notice_carries_the_filtered_grep_not_the_sed():
    """The notice's upgrade section uses the filtered grep (with the
    doubled backslash) and the four restore steps, not the old sed."""
    notice = (_REPO / "plans" / "V016_44_CONSUMER_NOTICE.md").read_text()
    assert "sed -i.bak" not in notice
    m = re.search(r"grep -vE '([^']+)' letta-dump\.sql", notice)
    assert m, "the notice carries no strip command"
    import tempfile

    with tempfile.TemporaryDirectory() as _td:
        out = _run_strip(m.group(1), Path(_td))
    assert "\\restrict" not in out and "\\unrestrict" not in out, out
    assert "keep-a" in out and "keep-b" in out and "keep-c" in out
    # and the restore steps name the volume and the env the witness passes
    assert "POSTGRES_USER=letta" in notice
    assert "listen_addresses=''" in notice
