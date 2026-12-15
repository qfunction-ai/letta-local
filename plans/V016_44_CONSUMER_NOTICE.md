# v0.16.44 consumer notice

**From:** the LettaLocal maintainers
**Date:** 2026-12-13 (draft; final at release)

This release makes the secure configuration the default. Each change below says what changes for consumers and how to opt out. Sections are added as each change lands.

## Required release-note lines

- A tool call that is rejected before execution (an unknown or disallowed tool, malformed arguments) is now checked for the canary first; its arguments are stored redacted, and the default agent loop (v3) also withholds them from the stream. The v2 loop has no streaming holdback yet: a v2 agent's raw tool-call chunks can be visible in the stream before the check runs (execution is still blocked and storage carries the marker) — a known limit, not claimed fixed.
- Context-ratio known limit: a run stops with `max_tokens_exceeded` when the prompt reaches 70% of the model's context window (the per-agent `token_budget_context_ratio`, clamped to at most 0.7). v3 compaction starts at 90%, so an agent whose context sits between 70% and 90% stops after its first step instead of compacting. Until this is fixed (planned for the next release), keep core memory and system prompts below 70% of the window, or use a larger-window model.
- Custom tools from different apps run as the same sandbox user: Landlock limits each tool's file reads to its own agent's folder, but separation between apps is not by user id. Per-app tool isolation is planned.
- The image's Python is 3.12.
- A `run_code` or `run_code_with_tools` call refused by the gate records a `tool_denied` audit event; the direct tool-run route answers 403 with the named reason.
- The vLLM reference proxy's API keys are letters and digits only, and its auth-map key is case-sensitive.
- App user assertions: `iss` is the app id, `aud` is the `deployment_id` from `GET /v1/admin/posture`, `sub` is the external user id; `exp` and `iat` are required (60-second leeway).

## What changes for consumers

### Encryption is required by default

**What changes.** Letta no longer stores secrets (provider API keys, MCP
tokens, agent credentials) in plaintext when no encryption key is set.
From this release:

- The server refuses to start without an encryption key.
- Writing a secret through the API refuses when no key is configured.
- In the single-container image, the startup script generates a key for you
  on first boot and refuses to continue when it cannot store one safely.

**Who is affected.**

- Docker Compose and external-database users must set `LETTA_ENCRYPTION_KEY`
  (a random string of at least 32 characters) in the environment before
  starting. Without it, the container exits immediately with an error that
  says so. One way to make a key:
  `python -c "import secrets;print(secrets.token_urlsafe(48))"`.
- The single-container image with a `/data` volume needs no change: the key
  is generated into `/data/letta/keys/encryption_key` on first boot and
  reused on every later boot.

  On Kubernetes, put `/data` on a persistent volume or set `LETTA_ENCRYPTION_KEY` from a Secret. Key generation refuses a tmpfs or overlay `/data`, but it cannot tell a disk-backed `emptyDir` from a persistent volume: a key generated there is lost with the pod, and every stored secret with it.

**The opt-out.** Setting `LETTA_ALLOW_PLAINTEXT_SECRETS=true` restores the
old plaintext behavior for deployments that cannot set a key: secrets are
stored unencrypted, with a warning. The opt-out is refused on a database
that is already encrypted — if the database carries the key check that the
preflight writes, the server and the preflight stop with the error
"this database is encrypted; the plaintext opt-out cannot be used on it".

**Rolling back to v0.16.43.** A database written by this release stores
marked ciphertext, which v0.16.43 can read — what it cannot read is the
key file. Before starting v0.16.43, set `LETTA_ENCRYPTION_KEY` to the
exact contents of the key file (`/data/letta/keys/encryption_key` inside
the container, or the file named by `LETTA_ENCRYPTION_KEY_FILE`), or the
older release cannot decrypt the stored secrets. Rolling back also meets
the newer database migrations in this release: restore your pre-upgrade
backup (both the data and the key). The full procedure — the separate
`keys/` backup, losing the key, maintenance mode, and the rollback steps —
is in [docs/backup-restore.md](docs/backup-restore.md).

### Applications (apps) and their organizations

**What changes.** The server can now register applications (apps) through
the admin API (`/v1/admin`, gated on the server password). A new app is
created together with its **own fresh organization**, named after the app:
an app's users and, in a later round, its credentials and data live in that
organization. An app can also be attached to a different organization; the
deployment's shared **default organization requires an explicit
acknowledgement** (a flag on the attach request, stored with the
attachment) because everything in it is shared. The app's credentials
(`llapp_…` bearer tokens) are shown once at creation, stored only as
hashes, and can be revoked; at most two active credentials exist per app.
An app credential is accepted on the data routes. An app request
carrying the `user_id` header is refused (401). An app with identity
configured names the acting user with a signed assertion (see the
delegated identity section); an app without identity config can use
only the user-less routes, or the README's
`LETTA_ALLOW_APP_USER_HEADER` migration switch (attribution only, off
by default).
Every data route enforces organization isolation: a request resolves only
rows inside the caller's organization, and an id naming a row in another
organization is refused with 404 — the same answer as an id that does not
exist.

**Who is affected.** Only deployments that start using apps. Existing data
stays exactly where it is: current users, agents and secrets remain in
their present organizations and are reached as before, with the admin
credential (the server password).

**Provider and model URLs from apps.** An app-supplied provider
base_url, agent model endpoint or embedding endpoint is checked when
written and when the provider is refreshed (resolve, then every
address): link-local, the cloud metadata names and addresses, loopback
and unspecified are refused; private ranges and public addresses are
accepted. Model-provider HTTP clients (the OpenAI-family SDKs, the
Anthropic SDK, the shared httpx client, the provider listing probes)
do not follow redirects: a 3xx is an error, never a hop to another
host — that guarantee holds only as of this version, so an endpoint
behind an open redirect cannot move traffic off-host. Embedding
configs written anywhere else (sources, folders, archives, imports)
are rebuilt from their handle server-side and carry no caller
endpoint.

**The opt-out.** None needed: nothing changes until an app is created. The
default organization cannot be attached to an app without the
acknowledgement flag, and there is no tool planned for moving existing
data between organizations.

### The server password is no longer accepted on data routes by default

**What changes.** The data routes (everything except the admin,
internal and documentation routes — in scope terms, the `app` and
`app_no_user` scopes: agents, blocks, chat/completions, conversations,
folders, groups, identities, jobs, MCP servers, messages, providers,
runs, sources, steps, tags, tools, model listing) refuse the server
password with 403. A request must carry an app credential, together
with the acting user named by a signed assertion (see the delegated
identity section).

**Who is affected.** Anyone calling data routes with the server password,
including the OpenAI-compatible endpoints (`/v1/chat/completions`,
`/v1/messages`, `/v1/models`) and any
script or integration that authenticates with the password. Existing
single-user setups that pass a `user_id` header alongside the password
are affected too: the header alone no longer carries authorization on
data routes.

**The two ways forward.**

1. **Use an app credential (the intended path).** Create an app through
   the admin API, attach it to an organization, and mint an `llapp_…`
   credential. Give the app a verified identity config and call data
   routes with that token plus the signed assertion header naming the
   acting user (the README's delegated-identity section has the
   details: the assertion header, the identity config, the claims —
   with `deployment_id` taken from the server's posture endpoint — and
   the `LETTA_ALLOW_APP_USER_HEADER` migration switch for unconfigured
   apps). An app without identity config may only use the user-less
   data routes (model listing), which resolve to the app's own
   organization, unless the migration switch is on.
2. **Set `LETTA_ADMIN_DATA_PLANE=allow` as a stopgap.** This restores
   the old behaviour (the server password with the `user_id` header, or
   the default user when the header is absent). Every such request logs
   a deprecation warning and writes an audit event (at most once per
   hour per route) saying the same thing. For local single-user use
   (one operator, the password in their own environment), this is a
   reasonable way to keep scripts working until they move to app
   credentials. Insecure loopback mode (`LETTA_SERVER_SECURE=false`,
   no password) is unaffected: the data plane stays open there without
   warnings.

**Before delegated identity.** An app
credential had to be accompanied by a `user_id` header naming a user in
one of the app's organizations (404 otherwise — the same response as a
user that does not exist). With delegated identity verified, that header
is refused for apps (401): the acting user is named by the signed
assertion, and an app without identity config can use only the
user-less routes (or the README's `LETTA_ALLOW_APP_USER_HEADER`
migration switch).
`X-Letta-Organization` is accepted only on an app request without a
user, naming one of the app's organizations.


### Tool-argument and tool-output validators are on by default, in audit mode

**What's scanned.** Every agent's tool arguments are checked before
execution: arguments are matched against the tool's JSON schema and
scanned for attack patterns (path traversal and SQL-injection markers).
In the v3 loop, tool outputs are also scanned for prompt-injection
patterns. This used to be off unless the teaching app explicitly
enabled it in agent metadata.

**What changes.** For an operator reading the audit event stream: new
`arg_validation_flagged` events appear for tool calls whose arguments
trip the validator. **v3 tool outputs change too**: output validation
used to be off unless the teaching app enabled it — now a v3 output
that trips the scanner gets the `[SECURITY WARNING]` appended where
before it passed through silently (unless the app had opted in, in
which case nothing changes). **Audit is the default**: a flagged call
is recorded and proceeds. Deployments that want the stricter posture
can set `LETTA_ARG_VALIDATION_MODE=deny`, in which case a flagged call
is refused (`argument_validation_failed`), and a validator crash
refuses too (fail closed). Under audit, a crash records the event and
proceeds.

**The opt-out.** Admin-only, with provenance, like the loop-detection
opt-out: disabling validation for one agent is a `content_validation_off`
row in the per-agent security overrides, written by the **admin**
credential and audited; re-enabling revokes the row and audits that
too. At upgrade, the landed overrides migration carried every agent
whose stored metadata had an explicit
`enable_content_validation: false` over as an **admin**
`content_validation_off` row — those agents **stay off** until an
admin re-enables one with
`PUT /v1/agents/{agent_id}/content_validation_opt_out` (the deny
flips off; the metadata route alone no longer re-enables). Going
forward an application
credential that sends `enable_content_validation: false` gets **403
"security opt-outs need the admin credential"** (and the agent is not
created or changed); `true` is still accepted. Metadata alone no
longer decides anything at runtime; import, clone and template copies
of the field are ignored and logged.

**Scope.** Output validation runs in the v3 loop only; the v1, v2 and
voice loops validate arguments but not outputs.

**Who is affected.** Operators reading audit event streams see new
events. Agents whose metadata had an explicit `false` stay off (see
the upgrade note). v3-loop agents whose apps had not opted in now see
the `[SECURITY WARNING]` appended to flagged tool output — that is a
visible change. Integrating apps: sending
`enable_content_validation: false` now gets 403; `true` is still
accepted. Other runs behave exactly as before unless `deny` is chosen.

**The deployment-level switch.** The `content_validation_default`
setting (environment variable `LETTA_CONTENT_VALIDATION_DEFAULT`,
`false` to disable) turns validation off for the whole deployment —
the operator's kill switch, warned once at startup. Per-agent opt-outs
remain admin-only regardless.
### The single-container image moves to postgres 17

The image base moves from the pg15 pgvector build to the pg17 build
(pinned by digest). Single-container deployments that carry a data
directory initialised by postgres 15 will not start: the image's
entrypoint detects the foreign major before anything touches the
directory, prints the dump-and-restore path, and exits. The data
directory is never initialised over and never deleted — move the data
with pg_dumpall from the old image, strip the old client's restriction
markers (the new client refuses a marker it did not mint and would
otherwise restore the later sections into the wrong database):

```bash
grep -vE '^\\(un)?restrict ' letta-dump.sql > letta-dump.clean.sql
```

then restore with the sequence the upgrade witness uses: start the new
image on an empty data volume with the postgres command overridden so
no server, migrations or seed run (`docker run -d --name <tmp>
-v <data-volume>:/var/lib/postgresql/data -e POSTGRES_USER=letta -e
POSTGRES_PASSWORD=<pw> -e POSTGRES_DB=letta <new-image> postgres -c
listen_addresses=''`), restore into it with the same user and database
(`docker exec -i <tmp> psql -U letta -d postgres -q <
letta-dump.clean.sql`), stop that container, and start the new image
normally on the same volume.

Postgres 16 data directories are refused the same way: postgres 17
cannot read a 16 directory, so those volumes follow the same
dump/restore path, with the same refusal and the same instructions. **Fresh installs
are unaffected** — a new volume is initialised directly at 17, and
compose deployments and external databases are unaffected because their
data directories belong to images matched to their own majors.


**One-way migration: no old-version replicas, and a compose rollback is a restore.** The
migration changes the database schema; the previous release cannot run against it. Do not run an
older-version replica against the migrated database next to the new server, and do not roll a compose
deployment back by swapping the image — restore the pre-upgrade backup instead (see
[docs/backup-restore.md](docs/backup-restore.md)). Before the first v0.16.44 server starts, stop
every v0.16.43 replica. The startup preflight cannot see a v0.16.43 server (it writes no heartbeat),
so this step is yours.
### Step counts are capped server-side

**What changes.** Requests that ask an agent for more than 50 steps in one
run are capped at 50; a request without a step count uses the default
(50), or the ceiling if it is lower. The cap is set with
`LETTA_MAX_STEPS_CEILING` (minimum 1): a value above it runs at the
ceiling and logs that it did. The ceiling bounds a single agent step loop;
group `max_turns` is a separate setting and each turn's agent step is
clamped individually.

**Who is affected.** Only callers that explicitly request more than 50
steps for one run (for example `max_steps=500`). Such runs stop at the
ceiling with the usual `max_steps` stop reason instead of running longer.

**The opt-out.** None: the ceiling exists to bound runaway loops. Raise
`LETTA_MAX_STEPS_CEILING` if your workload genuinely needs longer runs.

### Run budgets and the run wall clock are on by default

**What changes.** Every run is now bounded by two deployment defaults, on
top of the 50-step ceiling: a per-run token budget of 500,000
(`LETTA_DEFAULT_TOKEN_BUDGET_RUN`) and a run wall clock of 900 seconds
(`LETTA_RUN_WALL_CLOCK_SECONDS`, measured on the server's own compute —
for provider batches, provider queue time never counts). A run that
trips either stops with the existing `max_tokens_exceeded` stop reason,
logs the reason, and writes a `run_limit_tripped` security event. A
batch job whose accumulated compute time exceeds the wall clock fails
with the budget reason. Tool loop detection is also on by default
(window 8, threshold 4), merged under any stored policy.

**Who is affected.** Agents that legitimately consume more than 500,000
tokens or 15 minutes of compute in one run, and agents whose policies
have no loop detection of their own: on those agents the deployment
default refuses `run_code_with_tools` outright, and `run_code` runs
without tool source injected, unless the operator sets
`LETTA_ALLOW_RUN_CODE_WITH_TOOLS=true` (an admin-stored loop-detection
policy gates regardless of that switch).

**The opt-out.** An operator can lower a default or disable one
explicitly with `0` (a warning is logged at startup; negative values are
refused). Per-agent metadata values (`token_budget_run`,
`token_budget_step`, `token_budget_context_ratio`) can only lower
budgets: a per-agent `0`, a negative value, or a non-integer falls back
to the deployment default and is logged — only the operator's setting
can disable a budget. Stored per-agent run budgets above 500,000 clamp
at load. An admin can raise one agent's budget via the
`PUT /v1/agents/{agent_id}/run_budget_increase` route, which writes an
audited `budget_increase` override; it is honoured only when the
operator sets `LETTA_ALLOW_AGENT_BUDGET_INCREASE=true`.

### Loop-detection disables need the admin credential

**What changes.** `PUT`/`PATCH` on an agent's policy with
`loop_detection.enabled=false` returns 403 ("security opt-outs need the
admin credential") unless the request carries the admin credential. The
admin credential is the opt-out path in both forms: the policy write
above, or the dedicated admin route
`PUT /v1/agents/{agent_id}/loop_detection_opt_out` (and
`PUT /v1/agents/{agent_id}/content_validation_opt_out` for content
validation) — both write the same audited override rows as today's
paths. An
admin-approved disable records a `loop_detection_off` override (set by
the admin, audited); re-enabling removes it. Earlier app-set disables
stop counting: a stored disable without that admin override row falls
back to the deployment default at load, with a warning. The stricter
increase rule follows the same shape: an agent's raised budget comes
only from the admin-written override row's value, never from agent
metadata, which apps can write.

**Who is affected.** Applications that disabled loop detection on their
agents through the policy API, and operators relying on per-agent
metadata to raise budgets above the deployment default.

**The opt-out.** The admin credential: disable through an admin
request, and set `LETTA_ALLOW_RUN_CODE_WITH_TOOLS=true` if your
workload needs `run_code_with_tools` on agents whose loop detection
comes from the deployment default.




### The image carries three deliberate, dated vulnerability suppressions

The release gate fails on fixable CRITICAL/HIGH findings. Three groups
in the image are fixable upstream but not by this image's build, and
are suppressed in `.trivyignore.yaml` with an expiry; each suppression
dies on its date and the gate re-opens.

- **npm's bundled tar** (22 HIGH findings): the tar package ships
  inside the npm tree bundled in the official Node.js tarball. The
  fixes require tar 8, which npm's own code does not support yet (npm
  12.2.3 bundles 7.5.22; installing 8 breaks npm). Suppressed until
  2027-02-08, scoped to the bundled-npm path. **Reachable only when
  stdio MCP is enabled** — off by default — which runs local tools via
  npx and fetches packages.
- **the base layer's gosu** (26 findings): the gosu binary inside the
  pgvector base image. The runtime image does not carry it (the
  privilege drop runs through a setpriv-backed shim), but the scanner
  still reports the base layer's binary, so the findings remain until
  the base ships a gosu built on a fixed toolchain. Suppressed until
  2027-02-08, scoped to the gosu path.
- **fastmcp's server side** (2 findings, 1 CRITICAL and 1 HIGH): letta
  runs no fastmcp server and uses only its client (the Client class
  with the SSE and streamable-HTTP transports and client-side OAuth).
  Importing fastmcp loads server-side modules as a side effect, but the
  affected server-side components are never used by letta code — an
  import guard test enforces that against the whole `letta/` tree.
  Suppressed until 2027-02-07, scoped to the scanner's fastmcp package
  path.
### MCP server routes: unavailable servers answer 502, and by-name routes resolve in your organization

**Stdio MCP is admin-only.** Creating, updating, testing or connecting
an MCP server whose config is stdio needs the admin credential — a
stdio config runs a local subprocess, and its environment is tool code.
Apps get 403 with that reason. SSE and streamable-HTTP servers stay
app-scoped. The same rule now covers the agent-file import: importing
a file that declares a NEW stdio `mcp_servers` server with an app
credential answers **400 naming it**, no row is stored (the rule is
new names only — an existing server already stored in your
organization is simply reused and its id maps through, so an
export-then-import round trip of an agent that uses an admin-created
stdio server works), and a non-stdio entry that smuggles a
`stdio_config` under a NEW name is refused the same way. For the admin
with `MCP_DISABLE_STDIO=true` the same split holds: new stdio names
get the named 400, existing ones are reused. Managing a STORED stdio
server outside an agent run — the refresh, list-tools and add-tool
routes — also refuses an app with **403 before any connection is
attempted** (so never a 502); an app agent running a tool from an
admin-created stdio server stays allowed, because the admin chose the
command.

**What changes.** Two related changes on the MCP server routes.

1. When an MCP server's upstream connection cannot be established (for
   example a stdio command that fails to start), the resync and tools
   routes now answer **502 (bad gateway)** instead of 404. A 404 on these
   routes now always means the server does not exist **in your
   organization** — the isolation answer — and never a connection
   problem.
2. The routes that address an MCP server **by name** now resolve that
   name inside the caller's organization and refuse with 404 when the
   name is unknown or belongs to another organization. When
   `MCP_READ_FROM_CONFIG` is on (MCP servers read from the config
   file), the by-name routes refuse: a config-file server has no
   organization, so the name cannot be resolved — the refusal is
   deliberate fail-closed behaviour, not an error. Configure the server
   through the API instead.

**Who is affected.** Integrations that matched on the old 404 for a
connection failure must now match 502; integrations that addressed
config-file MCP servers by name through the API must switch to the API.

**The opt-out.** None: the by-name refusal fails closed on purpose. The
502 change has no opt-out; it makes the status codes unambiguous.

## Sandbox network: the default ports narrow, grants bind network egress to a tool's exact source, sandbox configs are admin-only

**What changes.** All sandbox types are affected: the environment-key
refusals and the spawn-time strip apply to Landlock, e2b, modal and
local alike.

**Which environment keys are refused where.** Keys that change how an
interpreter starts or which code it loads — `PYTHON*`, `LD_*`, `DYLD_*`,
`NODE_OPTIONS`/`NODE_PATH`/`NODE_TLS_REJECT_UNAUTHORIZED`,
`SSLKEYLOGFILE`, the native-code loaders (`OPENSSL_*`,
`GCONV_PATH`, `GLIBC_TUNABLES`, `LOCPATH`, `NLSPATH`), the resolver and
locale tunables (`HOSTALIASES`, `LOCALDOMAIN`, `RES_OPTIONS`), and the
shell start files (`BASH_ENV`, `ENV`, `SHELLOPTS`, `BASHOPTS`,
`BASH_FUNC_*`) — are
refused on agent environment variables and on sandbox-config
environment variables, and dropped at spawn from any stored row that
carries them. Egress keys — `*_PROXY`, `SSL_CERT_FILE`, `SSL_CERT_DIR`,
`REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `NODE_EXTRA_CA_CERTS`,
`CURL_HOME`, `AWS_CA_BUNDLE`, `GRPC_DEFAULT_SSL_ROOTS_FILE_PATH`,
`XDG_CONFIG_HOME`, `AWS_ENDPOINT_URL*` — are
refused on agent environment variables (apps cannot set them), but an
admin can put them on the sandbox-config environment so granted tools
get working egress behind a corporate proxy or a TLS-inspecting CA;
the server's own `SSL_CERT_FILE`/`SSL_CERT_DIR` reach tools the same
way. Every spawn applies the final code-loading strip over the
layered result, including the Modal path; egress keys survive there
only from the admin's sandbox-config rows and the server allowlist.
Proxy and CA settings for tools therefore go on the sandbox config
env (admin), never on agent env.

**Sidecar packages.** Extra Python packages are found through the
server process's own `PYTHONPATH`: the sandboxed tool script prepends
those entries to `sys.path` at startup (isolated mode ignores the
environment variable itself). Packages in `/extra-packages` stay
readable in the sandbox grant.

- **The default TCP connect list becomes DNS + https (53, 443).**
  Plain-HTTP 80 left the default. A deployment that needs 80 re-adds it
  with `LETTA_LANDLOCK_TCP_CONNECT_PORTS` (the operator's list). If your
  egress runs through the proxy, the proxy's port must be in
  `LETTA_LANDLOCK_TCP_CONNECT_PORTS` too (the default allows 53 and 443
  only).
- **Stored configs intersect with the operator's list at load.** A
  stored config that named a port the operator later removed no longer
  fails its every load: it runs narrowed to the ports still on the
  operator's list, with a warning naming what was dropped. When
  nothing survives, it runs on the operator's list, with a warning.
  **API writes still refuse** ports outside the operator's list.
- **Network egress for a tool now needs a grant.** A `requires_network`
  tool gets TCP connect only if an admin granted it network access via
  `POST /v1/admin/tools/{id}/network-grant` **and** the grant's hash
  still matches the tool's source code, pip/npm requirements, declared
  type, **name, `json_schema` and `args_json_schema` at run time**.
  Editing any of those — through any path (a rename or a schema PATCH
  included) — makes the stored grant no longer match: the tool loses
  network until an admin grants again, and the edit path also
  deletes the stale grant and audits a `tool_network_grant_voided`
  event under the caller's identity (the void fires only when a grant
  exists and the grant hash actually changed, so an identical
  re-upsert keeps its grant). The void event is deployment-scoped: it
  is visible through the admin's security-events listing
  (`GET /v1/security/events`), not to apps. Grants recorded by earlier builds stop
  matching after the hash changes (the runtime check fails closed: a
  stale grant means NO network, not unrevoked network). Revocation is
  `DELETE /v1/admin/tools/{id}/network-grant`, audited. If the grants
  store is unavailable (SQLite, or a lookup error), no tool gets
  network — fail closed, with a warning logged once at the first
  refusal. Startup logs the number of grants on the books.
- **The direct code-execution route (`POST /v1/tools/run`) no longer
  carries proxy or CA keys.** The `env_vars` an admin passes there are
  stripped of egress keys at submit time with an INFO log line naming
  what was dropped; set proxy and CA settings on the sandbox config
  (admin) instead, where granted tools pick them up.
- **Sandbox configs (and their environment variables) are
  admin-only.** An app credential creating, updating or deleting a
  sandbox config or a sandbox environment variable now gets 403 "sandbox
  configs need the admin credential". Reading is admin-only too (the
  scope table classifies the whole sandbox-config surface as admin);
  apps that only read configs must use an admin credential for those
  reads.
- **The upgrade strips network settings from stored configs, with a
  record.** Before .44 every config was made with the server password
  (configs record no creator), so the upgrade strips
  `allow_tcp_connect` and stored path grants from **every** stored
  config, fail closed, and writes exactly what it removed (config id,
  organization id, the removed fields and values, the timestamp) to the
  `sandbox_config_upgrade_strips` table. The dry run prints per-org
  counts. The downgrade restores from that table. **An admin
  re-grants** network for a tool with the network-grant API — network
  egress comes only from a grant now: a stored config's
  `allow_tcp_connect` or the `LETTA_LANDLOCK_ALLOW_TCP_CONNECT`
  environment variable no longer gives a non-granted tool network (the
  admin-scope config write and the ports narrowing still apply to
  granted tools).

**Who is affected.** Deployments whose network-enabled tools relied on
port 80 by default (re-add it via the operator env var); apps that
wrote sandbox configs or env vars (now 403 — switch to the admin
credential); tools marked `requires_network` whose grants are absent
(no network until an admin grants); operators reading the audit stream
(grant/void events).

**The opt-out.** None for the admin-only rule. The operator port list
is the deployment's network policy; stored configs narrow it, never
widen it.


## Health narrows to the coarse set; the detail moves to the admin posture

`/v1/health` now returns only: `status`, `version`, `secure_mode`,
`encryption`, `sandbox_enforced`. The sandbox detail fields consumers
may have read there — `sandbox_executor`, `allow_unsandboxed`,
`landlock_abi`, `landlock_net_rules_enforced`,
`audit_write_failures`, `sandbox_reduced_isolation` — moved to
`GET /v1/admin/posture` (admin credential). If you parsed health for
those, re-point to posture; `sandbox_enforced` is the derived public
signal that tools run isolated (an isolating executor with neither the
unsandboxed nor the reduced-isolation opt-in active — the kernel's
network-rules support does not factor in, because network tools already
fail closed without it and filesystem isolation still holds).
`/v1/ready/` is unchanged.

Compose deployments now require `LETTA_PG_PASSWORD` and
`LETTA_ENCRYPTION_KEY` in `.env` (compose refuses to start without
them; the README generates both, and the composed database URI no longer
falls back to the old default password). Existing volumes: if your
database still uses the old default password, follow the README's
rotation sequence (the password enters via stdin, never a command line);
while the server connects with the known default it logs a warning — the
value is never logged. The new `GET /v1/admin/posture` reports the
database-password state only as a boolean, never the value or its
length. The shipped `compose.yaml` also changed: the server image is
our published image at this release's version (no more upstream
`latest`), debug logging is off, and the host ports (8083, 8283 and
nginx's 80) publish on loopback only.

## Verified delegated identity 

An app can now verify its end users instead of naming them. With
identity configured on the app (admin-written `identity_config`),
requests carry a signed assertion in the `X-Letta-User-Assertion`
header; the server verifies it (inline public keys or OIDC via JWKS)
and maps the subject to a user by (organization, issuer, subject).
JIT provisioning is available per app but OFF by default.

**Assertion claims.** `iss` = the app id; `aud` = the deployment's
`deployment_id`, which an admin reads from `GET /v1/admin/posture`;
`sub` = the user's external subject; `exp` and `iat` required, the
lifetime at most the configured maximum (300 seconds or less),
60-second leeway. Every replica shares the id and a backup restore
keeps it; a deployment on a new database gets a new id, so re-configure
your apps' audience.

**Identity limits.** An app assertion lives at most 300 seconds plus
the 60-second leeway — short by design, so a replayed assertion dies
fast. For OIDC the ID token is accepted until its own `exp`; if your
issuer mints long-lived tokens, set `max_token_age_seconds` in the
app's identity config to bound them. Users are mapped on `sub` — never
on mutable claims like email, which can change hands.

**The trusted client `user_id` header is ended for apps.** An app
request carrying a `user_id` header is refused (401), whether or not
the app has identity configured. An app with identity configured acts
as the verified subject; an app without it can use only
`app_no_user` routes with the app-context actor. An operator may set
the migration switch (see the README: `LETTA_ALLOW_APP_USER_HEADER`,
default off) to restore the  attribution-only header behaviour
for apps WITHOUT identity config — a migration aid with a startup
warning; it never applies to apps with identity config. Example,
configured app (verified subject):

```
Authorization: Bearer llapp_...
X-Letta-User-Assertion: <signed assertion for the end user>
```

Example, unconfigured app under the migration switch:

```
Authorization: Bearer llapp_...
user_id: user-<uuid>        # attribution only — restored by the switch
```

There is **no per-user authorization inside an organization**:
verified identity gives attribution and organization isolation only —
a verified subject's user can do everything that user can do. There
is no `jti` replay check within the assertion's ≤300-second lifetime;
the app credential is also required on every request, which is the
replay boundary. Tokens are never logged; the `kid`, `iss` and `sub`
may appear in logs and audit events.
