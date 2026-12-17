# Start with pgvector base for builder
# digest = the OCI index sha for the 1.0.0-pg17 tag (docker buildx imagetools
# inspect pgvector/pgvector:1.0.0-pg17; recorded 2026-12-08)
FROM pgvector/pgvector:1.0.0-pg17@sha256:5b07d56d9dff59b4dcfa6bb385f1870c9c4a2f30389bab4444e8d361e0739061 AS builder
# Install Python and required packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    python3-full \
    build-essential \
    libpq-dev \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

ARG LETTA_ENVIRONMENT=DEV
ENV LETTA_ENVIRONMENT=${LETTA_ENVIRONMENT} \
    UV_NO_PROGRESS=1 \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PYTHON_INSTALL_DIR=/app/uv-python \
    UV_CACHE_DIR=/tmp/uv_cache

# Set for other builds
ARG LETTA_VERSION
ENV LETTA_VERSION=${LETTA_VERSION}

WORKDIR /app

# Now install uv and uvx
COPY --from=ghcr.io/astral-sh/uv:0.9.18@sha256:5713fa8217f92b80223bc83aac7db36ec80a84437dbc0d04bbc659cae030d8c9 /uv /uvx /usr/local/bin/

# The image's Python: one pinned uv-managed CPython under /app, the same
# minor CI tests on (.python-version 3.12). The patch pin joins the monthly
# dependency cadence (bump 3.12.12 here with the Dependabot pass). It must
# live under /app because the Landlock sandbox's allowed read paths cover
# /app but not /root, and the venv resolves its base interpreter through
# pyvenv.cfg's home.
RUN uv python install 3.12.12


# Copy dependency files first (cached unless pyproject.toml or uv.lock change)
COPY pyproject.toml uv.lock README.md ./

# Install dependencies before copying source — source changes don't invalidate the dep cache
# v0.16.40 C-2 step 1: explicit extras, not --all-extras. The dev extra is
# GONE (test tooling in a production image; 43 advisory IDs of noise — pytest,
# virtualenv, tornado, filelock). Remaining extras pending the consumer matrix
# (plans/V016_40_CONSUMER_EXTRAS_REQUEST.md): postgres+sqlite+server+external-tools
# are load-bearing for the rig; desktop/experimental/modal/profiling/bedrock/
# pinecone/redis/cloud-tool-sandbox await KEEP/DROP answers.
RUN uv sync --frozen --no-dev --python 3.12.12 \
    --extra postgres --extra sqlite --extra server --extra redis

# Copy the rest of the application code
COPY . .

# Install the letta package itself into /app/.venv now that the source is
# present (the sync ran before the source existed, so its project install is
# metadata-only). --no-deps: dependencies are already synced and cached.
RUN uv pip install --python /app/.venv/bin/python --no-deps .

# The runtime venv carries no build tooling: the venv bootstrap seeds
# wheel, and setuptools vendors wheel and jaraco.context copies under
# _vendor — none of which the runtime loads.
RUN rm -rf \
        /app/.venv/lib/python3.12/site-packages/wheel* \
        /app/.venv/lib/python3.12/site-packages/setuptools/_vendor/wheel-* \
        /app/.venv/lib/python3.12/site-packages/setuptools/_vendor/jaraco.context-*

# The venv must resolve its base interpreter inside /app (the Landlock
# sandbox's read rule covers /app but never /root): fail the build otherwise.
RUN case "$(grep '^home = ' /app/.venv/pyvenv.cfg | cut -d' ' -f3)" in \
        /app/*) ;; \
        *) echo "FATAL: the venv home is outside /app: $(grep '^home = ' /app/.venv/pyvenv.cfg)" >&2; exit 1 ;; \
    esac

# The managed CPython ships its own pip in its site-packages; the venv never
# loads it (include-system-site-packages = false), and an unmanaged pip would
# surface in the Trivy gate — delete it from the managed tree.
RUN rm -rf /app/uv-python/cpython-3.12.12-linux-*/lib/python3.12/site-packages/pip \
        /app/uv-python/cpython-3.12.12-linux-*/lib/python3.12/site-packages/pip-*.dist-info \
        /app/uv-python/cpython-3.12.12-linux-*/lib/python3.12/site-packages/setuptools \
        /app/uv-python/cpython-3.12.12-linux-*/lib/python3.12/site-packages/setuptools-*.dist-info

# The Landlock exec rule covers /app/.venv/bin only, so the venv's interpreter
# must be a REAL binary there (a symlink to /app/uv-python/bin would be denied
# at exec time on its resolved path).
RUN set -e; \
    rm -f /app/.venv/bin/python /app/.venv/bin/python3 /app/.venv/bin/python3.12; \
    cp /app/uv-python/cpython-3.12.12-linux-*/bin/python3.12 /app/.venv/bin/python; \
    ln /app/.venv/bin/python /app/.venv/bin/python3; \
    ln /app/.venv/bin/python /app/.venv/bin/python3.12; \
    /app/.venv/bin/python -c "import json, ssl; print('stdlib-ok')"; \
    /app/.venv/bin/alembic --help > /dev/null

# Runtime stage
FROM pgvector/pgvector:1.0.0-pg17@sha256:5b07d56d9dff59b4dcfa6bb385f1870c9c4a2f30389bab4444e8d361e0739061 AS runtime

# Overridable Node.js version with --build-arg NODE_VERSION (FULL version — the
# tarball checksums are pinned per version, so "22" would check nothing)
ARG NODE_VERSION=26.14.0
# sha256s from https://nodejs.org/dist/v${NODE_VERSION}/SHASUMS256.txt (captured
# 2026-12-08; v26 is the current LTS line, Lithium); the build verifies the
# download against these before extracting.
ARG NODE_SHA256_AMD64=9d71dc178e15eb59247e7acfc863b1ad501d0c8feffbec81ff775d43cfb0e8f1
ARG NODE_SHA256_ARM64=99064162db575e6a4cf77a6c34ea278b41d535808078766ec6ebd833915e872b

# npm, npx and corepack are removed on purpose after the Node tarball is
# unpacked: node stays, its package managers go (their bundled dependency
# trees cannot take the published fixes and the runtime never calls them
# itself). Stdio MCP servers configured with an absolute command or uvx
# are unaffected.

# Allow overriding the OpenTelemetry Collector version and let Docker inject TARGETARCH during build
ARG OTEL_VERSION=0.167.0
# sha256s from the release's per-asset sidecar files
# (https://github.com/open-telemetry/opentelemetry-collector-releases/releases/download/v${OTEL_VERSION}/otelcol-contrib_${OTEL_VERSION}_linux_<arch>.tar.gz.sha256);
# the release also publishes sigstore signatures for those files, which are
# NOT verified by this build. Recorded 2026-12-17.
ARG OTEL_SHA256_AMD64=d18d46290e760f6bdd3bed1a5d867e3431609532f429976d70082f37418872b8
ARG OTEL_SHA256_ARM64=2d5c09d39b8bfb3d5d86c6d5646388ffbd59c08262129e1efa0e24a969ee14ad
ARG TARGETARCH

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl python3 python3-venv libpq-dev redis-server && \
    apt-get install -y --no-install-recommends --only-upgrade \
        zstd=1.5.7+dfsg-1+deb13u1 \
        libzstd1=1.5.7+dfsg-1+deb13u1 \
        libc-bin=2.41-12+deb13u6 \
        libc6=2.41-12+deb13u6 \
        libc-l10n=2.41-12+deb13u6 \
        locales=2.41-12+deb13u6 \
        login.defs=1:4.17.5-0+deb13u1 \
        passwd=1:4.17.5-0+deb13u1 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*
# The --only-upgrade line above is a bridge: REMOVE it once the pinned
# base digest's snapshot carries the fixed zstd (1.5.7+dfsg-1+deb13u1),
# glibc (2.41-12+deb13u6) and shadow (login.defs and passwd
# 1:4.17.5-0+deb13u1).

# Node.js from the official nodejs.org tarball (https://nodejs.org/dist/),
# verified against the published SHASUMS256.txt lines (vendored as ARGs above)
# before extraction. No third-party apt repo, no pipe-to-bash: the bytes on the
# image are the bytes upstream published for this exact version.
RUN set -eux; \
    case "${TARGETARCH:-amd64}" in \
      arm64|aarch64) NODE_ARCH=arm64 ;; \
      amd64|x86_64|x64) NODE_ARCH=x64 ;; \
      *) echo "unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    NODE_TARBALL="node-v${NODE_VERSION}-linux-${NODE_ARCH}.tar.xz"; \
    curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/${NODE_TARBALL}" -o "/tmp/${NODE_TARBALL}"; \
    if [ "${NODE_ARCH}" = "x64" ]; then EXPECTED="${NODE_SHA256_AMD64}"; else EXPECTED="${NODE_SHA256_ARM64}"; fi; \
    echo "${EXPECTED}  /tmp/${NODE_TARBALL}" | sha256sum --check --status; \
    mkdir -p /usr/local/lib/nodejs; \
    tar -xJf "/tmp/${NODE_TARBALL}" -C /usr/local/lib/nodejs; \
    ln -sf "/usr/local/lib/nodejs/node-v${NODE_VERSION}-linux-${NODE_ARCH}/bin/node" /usr/local/bin/node; \
    NODE_DIR="/usr/local/lib/nodejs/node-v${NODE_VERSION}-linux-${NODE_ARCH}"; \
    rm -rf "${NODE_DIR}/lib/node_modules/npm" "${NODE_DIR}/lib/node_modules/corepack"; \
    rm -f "${NODE_DIR}/bin/npm" "${NODE_DIR}/bin/npx" "${NODE_DIR}/bin/corepack" \
          /usr/local/bin/npm /usr/local/bin/npx /usr/local/bin/corepack; \
    node --version; \
    if command -v npm >/dev/null 2>&1 || command -v npx >/dev/null 2>&1 || command -v corepack >/dev/null 2>&1; then \
      echo "npm/npx/corepack must not exist in the image" >&2; exit 1; \
    fi

RUN set -eux; \
    case "${TARGETARCH:-amd64}" in \
      arm64|aarch64) OTEL_ARCH=arm64 ;; \
      amd64|x86_64|x64) OTEL_ARCH=amd64 ;; \
      *) echo "unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    OTEL_FILENAME="otelcol-contrib_${OTEL_VERSION}_linux_${OTEL_ARCH}.tar.gz"; \
    echo "Downloading https://github.com/open-telemetry/opentelemetry-collector-releases/releases/download/v${OTEL_VERSION}/${OTEL_FILENAME}"; \
    curl -fsSL "https://github.com/open-telemetry/opentelemetry-collector-releases/releases/download/v${OTEL_VERSION}/${OTEL_FILENAME}" -o /tmp/otel-collector.tar.gz && \
    if [ "${OTEL_ARCH}" = "arm64" ]; then OTEL_EXPECTED="${OTEL_SHA256_ARM64}"; else OTEL_EXPECTED="${OTEL_SHA256_AMD64}"; fi && \
    echo "${OTEL_EXPECTED}  /tmp/otel-collector.tar.gz" | sha256sum --check --status && \
    tar xzf /tmp/otel-collector.tar.gz -C /usr/local/bin && \
    rm /tmp/otel-collector.tar.gz && \
    mkdir -p /etc/otel


# The privilege-drop call sites (the base image's entrypoint and our
# startup.sh) invoke gosu to drop to the postgres user. Every gosu binary
# the base ships - and every release upstream has published - carries
# Go-runtime findings no gosu release fixes, so the image ships a
# setpriv-backed shim instead (gosu-shim.sh, unit-tested), installed at
# the PATH-preferred location and covering every other copy. The call
# sites keep their spelling; no gosu binary exists in the image. The
# grep asserts the file at the runtime path is the shim before the smoke
# call — the gosu-path suppression below is only safe while that holds.
COPY gosu-shim.sh /usr/local/bin/gosu
RUN chmod 0755 /usr/local/bin/gosu && \
    grep -q '^exec setpriv' /usr/local/bin/gosu && \
    rm -f /usr/bin/gosu && \
    gosu nobody true

# Add OpenTelemetry Collector configs
COPY otel/otel-collector-config-file.yaml /etc/otel/config-file.yaml
COPY otel/otel-collector-config-clickhouse.yaml /etc/otel/config-clickhouse.yaml
COPY otel/otel-collector-config-signoz.yaml /etc/otel/config-signoz.yaml

ARG LETTA_ENVIRONMENT=DEV
ENV LETTA_ENVIRONMENT=${LETTA_ENVIRONMENT} \
    VIRTUAL_ENV="/app/.venv" \
    PATH="/app/.venv/bin:$PATH" \
    HOST=0.0.0.0 \
    POSTGRES_USER=letta \
    POSTGRES_DB=letta

ARG LETTA_VERSION
ENV LETTA_VERSION=${LETTA_VERSION}

# The flattened stage re-declares the base-copied values as literals;
# record this stage's live values so the flattened build fails loudly
# if a base-image bump drifts any of them.
RUN printf 'PATH=%s\nPG_MAJOR=%s\nPG_VERSION=%s\nPGDATA=%s\nLANG=%s\n' \
    "$PATH" "$PG_MAJOR" "$PG_VERSION" "$PGDATA" "$LANG" > /base-values.env

WORKDIR /app

# Copy virtual environment and app from builder
COPY --from=builder /app .

# A dangling interpreter must fail the BUILD, not the first boot: the venv's
# python and alembic run here, in the final stage, before anything else.
# The import runs against a THROWAWAY LETTA_DIR that this RUN removes —
# letta.log creates <LETTA_DIR>/logs at import, and a /root/.letta baked
# into the image would trip startup.sh's pre-v0.16.41 banner at runtime
# (skipping the LETTA_DIR export, breaking tool execution and the managed
# key path on every default deployment). The build fails if /root/.letta
# exists afterwards. No ENV LETTA_DIR is set: real pre-.41 volumes must
# still be detected.
RUN LETTA_DIR=/tmp/build-check /app/.venv/bin/python -c "import letta" && \
    LETTA_DIR=/tmp/build-check /app/.venv/bin/alembic --help > /dev/null && \
    rm -rf /tmp/build-check && \
    test ! -e /root/.letta

# Force DNS over TCP at runtime (Landlock sandbox blocks UDP; glibc resolver needs TCP)
# Handled by RES_OPTIONS=use-vc in the compose environment — no /etc/resolv.conf write needed.

# Create non-root user for running the Letta server.
# When using external Postgres/Redis (LETTA_PG_URI + LETTA_REDIS_HOST),
# set user: "1000:1000" and HOME=/home/letta in docker-compose.yml —
# NOTE: running AS the sandbox uid (1000:1000) means tools run without
# uid separation from the server; the server refuses tool execution
# unless LETTA_SANDBOX_REDUCED_ISOLATION=1 is set (the reduced-isolation
# opt-in). Any OTHER non-root uid (e.g. an OpenShift restricted-v2
# arbitrary uid) is refused outright — the opt-in does not cover it. The
# supported modes: run the server as root (the default; tools drop to
# this uid), the 1000:1000 mode with the opt-in, or the .44
# sandbox-sidecar profile (tools run in the sidecar under a distinct
# uid).
# When using internal Postgres/Redis, the container must run as root
# (the pgvector entrypoint uses gosu to drop to postgres).
# The user is created here so the image supports both modes.
RUN groupadd --gid 1000 letta && \
    useradd --uid 1000 --gid letta --shell /bin/bash --create-home letta && \
    mkdir -p /home/letta/.letta /data/logs && \
    chown -R letta:letta /home/letta/.letta /data/logs

# Copy initialization SQL if it exists
COPY init.sql /docker-entrypoint-initdb.d/
COPY letta-entrypoint.sh /usr/local/bin/letta-entrypoint.sh
RUN chmod 0755 /usr/local/bin/letta-entrypoint.sh

EXPOSE 8283

# The letta entrypoint wraps the base entrypoint with the embedded
# postgres data-directory major guard (see letta-entrypoint.sh).
ENTRYPOINT ["/usr/local/bin/letta-entrypoint.sh"]
CMD ["./letta/server/startup.sh"]

# The final stage is a flatten: everything the runtime stage built, copied
# into a fresh image so the base image's layers (the pgvector base's gosu
# binary among them) are not part of the shipped artifact at all. A copy
# carries neither the base's metadata nor ours, so every piece of image
# config is re-declared below; the revision label arrives from the build
# command's --label, which lands on the last stage.
FROM scratch AS flattened
COPY --from=runtime / /
ARG LETTA_ENVIRONMENT=DEV
ARG LETTA_VERSION
ENV PATH=/app/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/postgresql/17/bin \
    GOSU_VERSION=1.20 \
    LANG=en_US.utf8 \
    PG_MAJOR=17 \
    PG_VERSION=17.12-1.pgdg13+1 \
    PGDATA=/var/lib/postgresql/data \
    LETTA_ENVIRONMENT=${LETTA_ENVIRONMENT} \
    VIRTUAL_ENV=/app/.venv \
    HOST=0.0.0.0 \
    POSTGRES_USER=letta \
    POSTGRES_DB=letta \
    LETTA_VERSION=${LETTA_VERSION}
# The base-copied values above are literals; fail the build if any of
# them drifted from what the runtime stage recorded, then drop the file.
RUN set -eux; \
    printf 'PATH=%s\nPG_MAJOR=%s\nPG_VERSION=%s\nPGDATA=%s\nLANG=%s\n' \
      "$PATH" "$PG_MAJOR" "$PG_VERSION" "$PGDATA" "$LANG" \
      > /tmp/flattened-values.env; \
    diff /base-values.env /tmp/flattened-values.env; \
    rm -f /base-values.env /tmp/flattened-values.env
WORKDIR /app
ENTRYPOINT ["/usr/local/bin/letta-entrypoint.sh"]
CMD ["./letta/server/startup.sh"]
EXPOSE 5432 8283
VOLUME /var/lib/postgresql/data
STOPSIGNAL SIGINT
