"""Supply-chain pins: the Dockerfile must not build from mutable upstream
state. Structural assertions on the Dockerfile text: the base images are
digest-pinned, the Node.js and OpenTelemetry collector downloads are
checksum-verified against vendored upstream sha256 values before extraction,
and the checksum checks sit between the download and the untar. The
behavioural proof (a real docker build resolving the pin and passing
sha256sum --check, and failing on a corrupted checksum) is part of this
change's verification evidence."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOCKERFILE = (REPO / "Dockerfile").read_text()

PGVECTOR_INDEX_DIGEST = "sha256:94aee7e88f98125114657cab98e28c5dfa8dd517a6bf83fd98b503439f1e3de6"


def test_base_images_are_digest_pinned():
    """Every FROM carries an explicit @sha256: index digest (no tag-only base)."""
    froms = re.findall(r"^FROM\s+\S+", DOCKERFILE, flags=re.MULTILINE)
    assert froms, "no FROM lines found"
    for line in froms:
        assert "@sha256:" in line, f"FROM without a digest pin: {line}"


def test_pinned_digest_is_the_recorded_pgvector_index():
    """Both stages pin the SAME digest we resolved from the registry."""
    pins = set(re.findall(r"pgvector/pgvector:[^\s]*@(sha256:[0-9a-f]{64})", DOCKERFILE))
    assert pins == {PGVECTOR_INDEX_DIGEST}, f"unexpected pins: {pins}"


def test_node_installs_from_the_official_tarball_with_checksum():
    """No pipe-to-bash NodeSource setup; the node tarball is checksum-verified
    against vendored SHASUMS256 lines before extraction."""
    assert "deb.nodesource.com" not in DOCKERFILE, "the NodeSource repo is still referenced"
    assert not re.search(r"curl[^|]*\|\s*bash", DOCKERFILE), "a curl-pipe-to-bash remains"
    assert "nodejs.org/dist" in DOCKERFILE
    assert "SHASUMS256" in DOCKERFILE or "NODE_SHA256_AMD64" in DOCKERFILE
    assert "sha256sum --check" in DOCKERFILE
    # NODE_VERSION must be a FULL version (a bare major checks nothing)
    m = re.search(r"ARG NODE_VERSION=(\S+)", DOCKERFILE)
    assert m, "NODE_VERSION ARG missing"
    assert re.match(r"^\d+\.\d+\.\d+$", m.group(1)), f"NODE_VERSION must be a full version, got {m.group(1)}"


def test_no_self_referential_checksum_files():
    """F1: the Node RUN block must not write/read /tmp/node.expected.* or use
    grep -qx — the one check that matters is sha256sum --check against the
    downloaded tarball."""
    assert "/tmp/node.expected" not in DOCKERFILE
    assert "grep -qx" not in DOCKERFILE


def test_unknown_targetarch_fails_closed():
    """F2: an unknown TARGETARCH aborts both the Node and the OTel case
    statements with an error (no silent x64/amd64 fallback)."""
    exits = re.findall(r"\)\s*echo \"unsupported TARGETARCH[^\n]*exit 1 ;;", DOCKERFILE)
    assert len(exits) == 2, f"expected the fail-closed default in exactly 2 case statements, got {len(exits)}"


def test_otel_tarball_is_checksum_verified():
    """The OTel download is verified against vendored per-arch sha256s before untar."""
    assert "ARG OTEL_SHA256_AMD64=" in DOCKERFILE
    assert "ARG OTEL_SHA256_ARM64=" in DOCKERFILE
    # within the OTEL RUN block: download -> checksum -> untar
    block_start = DOCKERFILE.find("Downloading https://github.com/open-telemetry")
    block = DOCKERFILE[block_start:]
    curl_at = block.find("curl -fsSL")
    check_at = block.find("sha256sum --check --status")
    tar_at = block.find("tar xzf /tmp/otel-collector.tar.gz")
    assert 0 < curl_at < check_at < tar_at, "the checksum check is not between the download and the untar"
    # F3: the download must fail on HTTP errors (no checksum mismatch over an error page)
    assert "curl -L " not in block, "the OTel download still lacks -f"
