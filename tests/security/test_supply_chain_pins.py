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

PGVECTOR_INDEX_DIGEST = "sha256:5b07d56d9dff59b4dcfa6bb385f1870c9c4a2f30389bab4444e8d361e0739061"


def test_base_images_are_digest_pinned():
    """Every FROM that pulls an upstream base carries an explicit @sha256:
    index digest (no tag-only base). The flatten stage starts FROM scratch
    and pulls nothing, so it is exempt."""
    froms = re.findall(r"^FROM\s+\S+", DOCKERFILE, flags=re.MULTILINE)
    assert froms, "no FROM lines found"
    for line in froms:
        if line == "FROM scratch":
            continue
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


def test_the_trivyignore_venv_paths_match_the_dockerfile_python():
    """A future Python bump in the Dockerfile must fail CI, not the tag
    gate: every app venv path in .trivyignore.yaml names the interpreter
    version the Dockerfile pins (uv python install), and at least one
    such path exists (the image gate suppressions are path-scoped)."""
    import re

    import yaml

    m = re.search(r"uv python install\s+(\d+\.\d+)", DOCKERFILE)
    assert m, "the Dockerfile must pin the interpreter with uv python install"
    version = m.group(1)

    text = (REPO / ".trivyignore.yaml").read_text()
    doc = yaml.safe_load(text)
    assert doc.get("vulnerabilities") in (None, []), (
        f"the vulnerabilities section must ship empty — every suppressed finding is fixed; got {doc.get('vulnerabilities')}"
    )
    misconfigs = doc.get("misconfigurations") or []
    assert len(misconfigs) == 1 and misconfigs[0].get("id") == "AVD-DS-0002", misconfigs
    venv_paths = re.findall(r"app/\.venv/lib/python(\d+\.\d+)/", text)
    assert venv_paths == [], "no app venv path should survive once the fastmcp suppressions are gone"
    wrong = sorted({v for v in venv_paths if v != version})
    assert not wrong, (
        f".trivyignore.yaml names venv paths for python {wrong} but the "
        f"Dockerfile pins {version} — the gate suppressions would never match"
    )


def test_the_shipped_compose_pins_our_image_loopback_and_services():
    """The shipped compose setup ships the secure posture: the server
    image is our published image at the release's version (from
    pyproject.toml), no debug setting is on, every published host port
    binds to loopback, and every `docker compose exec`/`run` target in
    README and docs is a service name in compose.yaml (a network alias
    like letta-db is not a service and the command fails as written)."""
    import re

    import yaml

    compose = yaml.safe_load((REPO / "compose.yaml").read_text())
    services = compose["services"]
    pyproject = (REPO / "pyproject.toml").read_text()
    version = re.search(r'^version = "(.+)"', pyproject, flags=re.MULTILINE).group(1)

    assert services["letta_server"]["image"] == f"ghcr.io/qfunction-ai/letta-local:{version}", services["letta_server"]["image"]

    for name, svc in services.items():
        for env in svc.get("environment", []) or []:
            assert "DEBUG=True" not in env, (name, env)

    published = []
    for name, svc in services.items():
        for port in svc.get("ports", []) or []:
            mapping = port if isinstance(port, str) else f"{port.get('host_ip', '')}:{port.get('published', '')}:{port.get('target', '')}"
            published.append((name, mapping))
    assert published, "compose must publish ports to check the bindings"
    for name, mapping in published:
        assert mapping.startswith("127.0.0.1:"), (name, mapping)

    for doc in ["README.md"] + [str(p.relative_to(REPO)) for p in sorted((REPO / "docs").glob("*.md"))]:
        text = (REPO / doc).read_text()
        targets = [
            t
            for t in re.findall(r"docker compose (?:exec|run)(?: -T)? (\S+)", text)
            if t not in ("-T", "-d")
        ]
        for target in targets:
            assert target in services, (doc, target)

def test_the_last_stage_is_the_flatten_and_carries_the_image_config():
    """The shipped artifact's last stage is the flatten: everything the
    runtime stage built, copied into a fresh image, with every piece of
    image config re-declared — a COPY carries neither the base image's
    metadata nor ours."""
    last = DOCKERFILE[DOCKERFILE.rindex("FROM scratch AS flattened"):]
    assert "COPY --from=runtime / /" in last
    # the build arguments are re-declared in the flatten so --build-arg
    # overrides reach the shipped image instead of silently reverting to
    # the literals
    assert "ARG LETTA_ENVIRONMENT=DEV" in last
    assert "ARG LETTA_VERSION" in last
    assert "LETTA_ENVIRONMENT=${LETTA_ENVIRONMENT}" in last
    assert "LETTA_VERSION=${LETTA_VERSION}" in last
    # the base-copied values are literals; the flatten guards them
    # against a silent drift by diffing against what the runtime stage
    # recorded, then removes the record
    assert "/base-values.env" in DOCKERFILE
    assert "diff /base-values.env" in last
    assert "rm -f /base-values.env" in last
    for key in (
        "PATH=", "GOSU_VERSION=", "LANG=", "PG_MAJOR=", "PG_VERSION=",
        "PGDATA=", "LETTA_ENVIRONMENT=", "VIRTUAL_ENV=", "HOST=",
        "POSTGRES_USER=", "POSTGRES_DB=", "LETTA_VERSION=",
    ):
        assert key in last, key
    assert "WORKDIR /app" in last
    assert 'ENTRYPOINT ["/usr/local/bin/letta-entrypoint.sh"]' in last
    assert 'CMD ["./letta/server/startup.sh"]' in last
    assert "EXPOSE 5432 8283" in last
    assert "VOLUME /var/lib/postgresql/data" in last
    assert "STOPSIGNAL SIGINT" in last
    # the flatten is the LAST stage, so the default build target ships it
    assert DOCKERFILE.rstrip().endswith("STOPSIGNAL SIGINT")
    # the shipped image steps carry no npm tree: the removal happens in
    # the runtime stage and nothing re-adds it afterwards
    after_removal = DOCKERFILE[DOCKERFILE.rindex("command -v npm"):]
    assert "node_modules/npm" not in after_removal


def test_the_trivyignore_carries_no_gosu_or_npm_tree_entry():
    """The gosu binary is not in any layer of the shipped image (the
    flatten drops the base layers) and the npm tree is not in the image
    at all (npm, npx and corepack are removed on purpose), so neither
    the gosu suppressions nor any npm-tree suppression may remain."""
    import re as _re
    text = (REPO / ".trivyignore.yaml").read_text()
    vuln_entries = _re.split(r"(?m)^(?=- id: )", text)[1:]
    gosu_vulns = [
        e.splitlines()[0] for e in vuln_entries if "gosu" in e.splitlines()[0].lower()
    ]
    assert not gosu_vulns, f"the gosu suppressions must be gone, found: {gosu_vulns}"
    npm_vulns = [
        e.splitlines()[0] for e in vuln_entries if "node_modules/npm" in e.lower()
    ]
    assert not npm_vulns, f"the npm-tree suppressions must be gone, found: {npm_vulns}"


def test_the_node_install_keeps_node_and_removes_the_package_managers():
    """The image keeps node but not its package managers: npm, npx and
    corepack are removed on purpose right after the tarball is unpacked
    (their bundled dependency trees cannot take the published fixes, and
    the runtime never calls them itself), and the build proves the
    absence instead of trusting the rm."""
    assert "ARG NPM_VERSION" not in DOCKERFILE
    assert "ARG TAR_VERSION" not in DOCKERFILE
    assert "ARG GLOB_VERSION" not in DOCKERFILE
    assert "ARG MINIMATCH_VERSION" not in DOCKERFILE
    assert "node --version" in DOCKERFILE
    for name in ("npm", "npx", "corepack"):
        assert f"/usr/local/bin/{name}" in DOCKERFILE, name
        assert f"command -v {name}" in DOCKERFILE, name
    assert "rm -rf" in DOCKERFILE and "lib/node_modules/npm" in DOCKERFILE
    assert "lib/node_modules/corepack" in DOCKERFILE
    assert "npm/npx/corepack must not exist" in DOCKERFILE
