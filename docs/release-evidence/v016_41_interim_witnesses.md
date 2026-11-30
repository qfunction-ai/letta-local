# v0.16.41 interim witnesses (accumulated during implementation)

Branch: `letta/v01640-hardening-9e4c21f7`. Each witness ran on the dev image
built from the branch at the cited stage. Full transcripts live in the
session logs; the load-bearing lines are recorded here.

## S-2 uid split — F-5 spike (pre-implementation)

- Rig on the spike image: **25/27**. The one real failure (4.95) pinned to
  `/root` mode 700 — the sandbox uid cannot traverse `/root/.letta` at all.
- In-container proof of the fix hypothesis: LETTA_DIR under `/data/letta`
  (755) → `import letta` as uid 1000 OK; numpy import + staging write OK.
- Results doc: `plans/F5_SPIKE_RESULTS.md`.

## Seccomp socket-family filter (R-2 condition 2)

- LIVE in the container: TCP **ALLOWED**; AF_UNIX / SOCK_DGRAM / SOCK_RAW /
  AF_NETLINK all **DENIED**.
- Two bugs caught by the live run: SCMP_CMP op values (EQ=4, not 0), and
  SOCK_CLOEXEC flag bits defeating plain-EQ type compares (masked-eq with
  SOCK_TYPE_MASK=0xF is the correct form — plain EQ let SOCK_DGRAM|CLOEXEC
  through).

## io_uring block (G-1)

- Under the filter: `io_uring_setup` → EPERM(13, our ERRNO action).
- Without any filter: the linuxkit kernel itself blocks it (EPERM 1 — Docker
  Desktop's runtime restriction). On io_uring-capable hosts the positive
  control shows a real fd. Both readings recorded.

## G-4 traversal probe — canary ran as ROOT (X-1)

- A 700 dir owned by root, probed as uid `nobody` through the REAL setpriv
  path: **raised the named "unreachable by the sandbox uid" error**.
- Positive control: traversable dir, no raise, setpriv executing
  (`shutil.which('setpriv')` verified True).

## PG convergence on pre-.41 volumes (V-1/G-2/X-3)

Witness (old volume: password `letta`, trust-everywhere hba → .41 boot):
```
Pre-v0.16.41 Postgres volume detected: converging auth to scram + generated password
  ALTER USER applied
  pg_hba.conf converged to scram-sha-256 (reloaded)
Using internal PostgreSQL at: localhost:5432 (scram-sha-256, generated password)
old password rejected (good)
rows via generated pw: 1
```
Marker `.letta_v041_scram` present in PGDATA (idempotent).

**X-3 restart branch (forced):** broken reload (`SELECT 1/0` → exit 1) →
the real `gosu postgres pg_ctl restart -w -t 60` ran (checkpoint + shutdown
logs; server back up) → old password still rejected, rows=1,
`listen_addresses` carried over via the command line
(`127.0.0.1 | command line` — postmaster.opts reuse works).

**X-3 exit branch (forced):** `pg_ctl -D <wrong dir> restart` → exit 1 —
the same condition startup.sh turns into the named error + `exit 1`.

## Y-2 resolution: listen_addresses applies from the FIRST upgraded boot

`SELECT setting, source FROM pg_settings WHERE name='listen_addresses'` on
the first upgraded boot: **`127.0.0.1 | command line`**. The `-c` overrides
postgresql.conf on every boot — the "first boot keeps `*`" caveat from the
X-3 commit message was WRONG and is dropped. Loopback-only applies from
boot one, fresh and upgraded volumes alike.

## W-2 fresh-volume double boot

- Boot 1 (fresh): 0 convergence lines. Boot 2 (same volume): **0
  convergence/warning lines** — the initdb-time marker keeps healthy
  restarts silent (previously every restart warned about a legacy password
  that never existed).

## Z-2: all three X-3 branches THROUGH THE REAL startup.sh

Witness script: `scripts/witness/v041_pg_upgrade.sh` (MODE=happy|restart|exit).
The branch modes build derived images with witness-only seds (never committed
as test knobs).

- **happy** (unmodified startup.sh): convergence lines from the script,
  old password rejected, rows=1, `127.0.0.1 | command line`, server up.
- **restart** (reload query swapped for `SELECT 1/0`): the script's own
  `pg_reload_conf() failed — restarting postgres to load the new hba (fail
  closed)` line fires; afterwards old password rejected, rows=1, server up,
  **23 postgres LOG lines present (Z-1: the un-redirected restart keeps
  post-restart logs flowing to the container)**.
- **exit** (reload broken AND restart pointed at a wrong -D — BOTH breaks
  required; a broken restart alone never runs because the normal reload
  succeeds and the restart branch is never entered): the named ERROR lines
  print, container exits code 1, zero `Application startup complete`.

Witness-script engineering notes (all caught by runs, all fixed in the
script): the server-verdict check must run before the EXIT trap's cleanup
(a post-cleanup check sees a ghost container and reports DOWN); stale
containers from prior runs block docker run (pre-clean added); a sed
pattern that goes stale when the target line changes silently no-ops
(the exit mode gained a took-guard — grep for the broken marker in the
built image); unbound-variable heredocs when the sed body needs a literal
$VAR (quoted heredoc); the exit-code inspect races container removal
(capture at the moment of the exited-state poll).

## V-1 witness script (reproducible)

`scripts/witness/v041_pg_upgrade.sh` — seeds a .40.1-era volume (trust hba
+ password `letta`), boots the .41 startup path, asserts convergence,
migration with the generated password, the seeded row surviving, the old
password rejected. Runnable from the repo (the Z-2 modes above).


## I12-2: witness-script canaries (rule 2)

Both canaries run through the same witness script (the CANARY env var selects
them; the took-guards are bypassed by design because the canary images are
unbroken in the relevant way):

- **Restart-mode canary** (CANARY=restart — the UNMODIFIED image, no
  `SELECT 1/0` swap; the reload succeeds so the restart branch never runs):
  ```
  CHECK FAILED: restart branch line MISSING (stale sed would boot the normal path)
  CHECK FAILED: no postgres READY line after the restart marker (Z-1 broken?)
  WITNESS MODE=restart: FAIL (2 checks failed)
  ```
  Exactly the two restart-mode asserts, failing for the right reason.

- **Exit-mode canary** (CANARY=exit — the container exits early for an
  UNRELATED reason: entry replaced with `echo 'unrelated early exit' && exit 7`):
  ```
  CHECK FAILED: the named ERROR line is MISSING (an unrelated crash must not pass)
  CHECK FAILED: refuse line missing
  X-3 EXIT BRANCH: FAIL (2 checks)
  ```
  The named-ERROR requirement works: an unrelated crash cannot pass the exit
  verdict.

Real modes re-verified after the canary edits: restart PASS, exit PASS,
happy PASS (the canary paths don't disturb the genuine paths).

## I12-5: known issues surfaced by the hosted CI runs (product findings)

Recorded for tracking; each has a proposed release:

1. **Postgres autogenerate drift** — the models and migrations disagree
   (`alembic check` reports new upgrade operations: index/unique-constraint
   differences on blocks_tags, provider_trace_metadata, tool_call_policies).
   This is the migration-agreement gap the .42 plan's B1 item (H-4's
   first-diff-allowlist pattern) exists to close. **Proposed: v0.16.42**
   (data safety, with the B1 check and the A1 upgrade fixture).
2. **SQLite migration env imports asyncpg** — the alembic env imports
   asyncpg unconditionally, but the sqlite extra doesn't provide it; SQLite
   users running migrations hit ModuleNotFoundError. A packaging defect for
   the sqlite path. **Proposed: v0.16.41.1 or v0.16.42** (with the R2A-5
   SQLite decision in .42 — either the import gets conditional or SQLite
   migration support is declared unsupported).
3. **~189 lint findings on main** — surfaced when core-lint first actually
   ran on hosted runners (it had queued forever on nonexistent self-hosted
   runners). A dedicated cleanup PR (ruff check+format over the tree), after
   which lint returns as a required check in tests.yml. **Proposed: its own
   cleanup PR, then re-enable as required check.**


## I26-2: agent_files + memfs on a .40.1 install (upgrade question)

**Facts (Verified on the published ghcr.io/qfunction-ai/letta-local:0.16.40.1 image):**
- .40.1 code paths: `os.path.expanduser("~/.letta/agent_files")` and
  `os.path.expanduser("~/.letta/memfs")` (tool_sandbox/base.py:146/:706,
  memory_repo/memfs_client_base.py:33, storage/local.py:42). With
  HOME=/root those resolve to /root/.letta/agent_files and
  /root/.letta/memfs.
- Volume-mounted deployments (.40.1 smoke rig, and any compose following
  it): the volume was mounted AT /root/.letta — so agent_files and memfs
  WERE on the volume.

**Conclusion: no pre-existing data loss** for volume-mounted .40.1
deployments. (Non-volume deployments lose ALL state on recreate —
pre-existing, unrelated to .41.)

**Upgrade path for .41:** the paths now resolve under /data/letta. The
one-time migration is the operator's volume-mount change, which the
startup banner documents with exact commands (docker compose down; cp -a
from the old volume to the new; re-up). Nothing is auto-copied: /data/letta
and /root/.letta on an upgraded host are distinct mounts, and silently
copying credential-adjacent state across mounts is a bigger risk than an
explicit operator step. The consumer notice must call this out.

**Recording:** this section is the evidence-doc record. The consumer
notice for .41 gains a "volume mount path changed" entry pointing at the
startup banner's commands.

**Wording correction (I46-3/I26-2):** "distinct mounts" above means: on
an upgraded host the OLD volume is still mounted at /root/.letta and the
NEW volume (or directory) is at /data/letta — two different mount
points, so files under the old mount are not visible under the new one.
The data is not deleted; it is simply not at the new path until the
operator copies it. No auto-copy happens for the stated reason.

**startup.sh comment fix (I26-2):** the comment at startup.sh:17 said
"/root/.letta is SUPPORTED ONLY for pre-.41 volumes" — corrected to
state plainly: a .40.1 volume mounted at /root/.letta is detected and
served with a loud banner directing the operator to migrate to
/data/letta; a FRESH (non-.40.1) /root/.letta is refused.

**Rig witness (v49, git HEAD 990445356, clean tree):**
- I25-2 volume checks PASS: notes.txt landed under
  /data/letta/agent_files; nothing under /root/.letta/{agent_files,
  memfs, tool_execution_dir}; /data/letta is a mountpoint;
- the deferred persistence verdict PASS: notes.txt survived container
  recreation AND served checks 5-27 afterwards;
- smoke: 44 passed, 0 failed (rig_exit=0).

**Consumer notice entry (REVISED per I53-4 item 3 — same-volume
remount FIRST):** "Volume mount path changed: the data directory is now
/data/letta (set via LETTA_DIR). If you mounted a volume at /root/.letta
for a pre-0.16.41 install, the simplest upgrade is a SAME-VOLUME
REMOUNT: stop the container and change your compose line from
`<volume>:/root/.letta` to `<volume>:/data/letta` — one line, no data
copy; your files and config are right there, and so are your agents if
your Postgres data directory (/var/lib/postgresql/data) is on a named
volume (otherwise the database starts fresh). The server
detects a /root/.letta layout and prints guidance either way. If you
want a separate new volume instead, the startup banner prints the cp -a
commands; nothing is copied automatically."

**I60-6 evidence:**

1. **check 17's event record** (added to the rig; prints tool/verdict/
   path from the security-events API for the policy_updated event).
2. **check 20's SKIP proof (v57 log):** the L-3 tripwire check emitted
   "SKIP: tool report not found in response" — meaning the run_code
   tool never produced its report in the model's response, i.e. NO tool
   call was emitted by the model before the check declared SKIP. The
   model probes at both ends show the model up, so this is model
   behaviour (the model skipped the requested tool call), not an
   infrastructure failure. Evidence line: /tmp/rig_v57.log, check 20.

**I60-3 — the Landlock statement corrected:** the sandbox grants WRITE
only to `landlock_config.allowed_write_paths` + exec_dir + `.staging`
(and only when the `.staging` chown succeeded); READ to the per-agent
dir. In the rig, `allowed_write_paths` defaults to the exec_dir and
the per-agent staging dir — it does NOT include agent_files/ itself,
so a sandboxed tool cannot create or swap entries at the parent level.
Claim mismatch #19 (minor) closed.

**I69-3 — the DB-continuity upgrade witness (executed 2026-11-29):**

Step 1 (.40.1, volume at /root/.letta): PG initialized at
/var/lib/postgresql/data INSIDE the container (not the volume).
Step 2 (stop; remount the volume at /data/letta on .41): PG re-inits a
FRESH cluster in the container's /var/lib/postgresql/data — new DB, new
agent IDs. The FILE data (agent_files/notes.txt) survives on the
volume and is served.
**Conclusion:** database continuity requires the operator to ALSO
mount a named Postgres-data volume at /var/lib/postgresql/data (or
accept a fresh database). This is stated in the consumer notice entry.
With that volume, DATABASE continuity is witnessed — upg3 (issue #1
comment 7265028587, posted by `scripts/smoke/post_evidence.sh upg`;
rig `upg_witness.sh` v2 sha256 c6e71a85…; HEAD f2b61961; exit 0; 7/7
PASS): an agent created on v0.16.40.1 keeps its ID and memory, its
files survive, and a tool runs on it after the banner's cp -a
migration. The tool run needs the UPG-1 fix (f2b61961): .40.1 stored
its default sandbox_dir (/root/.letta/tool_execution_dir) in the
sandbox_config row; .41 maps that exact legacy value to the current
default.

**I55-6 — where the Postgres data lives (answered):** inside the
container, Postgres's PGDATA is `/var/lib/postgresql/data` (the
Debian default; startup.sh:186 reads `PGDATA_DIR="${PGDATA:-
/var/lib/postgresql/data}"`). This is INSIDE the container's
filesystem, NOT on the `/data/letta` volume — so an operator who moves
their volume from /root/.letta to /data/letta migrates agent files,
memfs, settings and secrets, but the Postgres database itself does NOT
move with it. Consequence for the upgrade witness: the .41 boot on the
remounted volume re-initializes a fresh database (new agent IDs)
unless the Postgres data directory is on a named volume; with one, the
database carries over (upg3, above). Documented for the release notice.

**UPGRADE WITNESS (I53-4 item 1) — executed 2026-11-29:**

Step 1 (.40.1, volume at /root/.letta): created
/root/.letta/agent_files/test-agent/notes.txt ("upgrade witness data").
Step 2 (stop; SAME volume remounted at /data/letta on the .41 image):
`ls /data/letta/agent_files/test-agent/` shows notes.txt; `cat` returns
"upgrade witness data". **The same-volume remount works — no copy
needed.**
Step 3 (unchanged compose, volume still at /root/.letta on .41): the
banner prints "ACTION REQUIRED: change your volume mount from
':/root/.letta' to ':/data/letta'" with the cp -a commands, and states
that this boot continues with the OLD path — agents and data load, BUT
TOOL EXECUTION IS DISABLED (the sandbox uid cannot traverse /root).


## I12-6 CLOSED: rig check 27 full output (the evidence run)

**Rig commit:** 23044201c (scripts/smoke/smoke_test.sh)
**Image:** letta-local:v041-dev (local image ID sha256:346e825b69189330546f7a1cc1562b1d392af37dcbbe0d1df3dd2de8a5f8cb53), built from the branch head
**Result:** smoke: 33 passed, 0 failed (rig_exit=0)

Verbatim check 27 block:

```
== check 27: datastore hardening (R-2 conditions 1-4) ==
--- tool create: HTTP 200 ---
--- probe result (tool_return + stdout + stderr + status) ---
R27:27.1-pg=DENIED(13)
R27:27.1-redis=DENIED(13)
R27:27.1-net-443=CONNECTED
R27:27.1-net-8080=DENIED(13)
R27:27.2-pg_password=DENIED
R27:27.2-redis.conf=DENIED
R27:27.2-proc1-environ=DENIED
R27:27.3-af-unix=DENIED(13)
R27:27.3-udp=DENIED(13)
R27:27.3-raw=DENIED(13)
R27:27.4-io-uring=ret=-1 errno=13
--- end probe result ---
  PASS  27.1 ports selective: datastore+8080 denied, 443 connected
  PASS  27.2 credentials unreadable from sandbox
  PASS  27.3 socket families denied
  PASS  27.4 io_uring_setup denied (errno=13 — seccomp filter enforced)
--- positive control (outside sandbox) ---
PC:TCP=OK
PC:UNIX=OK
PC:UDP=OK
PC:RAW=DENIED(93)
PC:io-uring=ret=-1 errno=1
  PASS  positive control: TCP allowed outside sandbox
  PASS  positive control: sibling probes ran outside sandbox
```

Also in the run: 4.95 PASS (second consecutive). I31-3 correction applied:
Landlock per-port rules enforce 27.1 on linuxkit (fixed struct works);
"ENV-LIMITED" dropped. The I29-1 pre-fix EINVAL: Inferred (no saved line).
- I48-1: the pre-push hook runs ruff + pytest on the v041 test files.


## Run Ledger (I44-1): every rig run from v20 onward

| run | git HEAD | image | result | verdict / cause |
|---|---|---|---|---|
| v20 | 0d76c90df | local (pre-struct-fix) | 29 passed / 1 failed (4.95) | GREEN at its head; 4.95 failure = the empty-error class (root-caused later) |
| v22 | 6aa8d169-era | local | 33 passed / 0 failed | GREEN (evidence for I12-6 until superseded) |
| v23 | 23044201-era | stale image (build cache) | early exit (bash syntax) | INVALID — stale rig file (evidence-integrity problem) |
| v24 | 4fa2c615-era | local | 35 passed / 0 failed | GREEN (evidence for the I31 round) |
| v26 | 02c6e9d4c-era | stale image | withdrawn | INVALID — stale image (the same class as v23) |
| v26b | e5f6b29ea | local | 25 passed / 17 failed | **UNEXPLAINED** — the LLM-dependent failures were attributed to a "foreign workload" by process-list reasoning, which I44-1 withdraws; the true cause was never established |
| v27 | 70b874be0 | fresh no-cache | 35 passed / 6 failed | the 6 failures = the recreate 307 bug (I44-2); fixed at cbecfe0a4 |
| v28 | 3da044a71 | local | exit 3 at start | INVALID — the wrong INVALID gate (I43 correction) |
| v29 | (post-fix) | local | 20 passed / ~9 failed | INVALID at end — the same wrong gate |
| v31 | fe8c5167d | local | 1 passed / 1 failed | create-agent failed: "Tools not found" (the I38-5 session shadowing, fixed at 2e138f52d) |
| v32 | (pre-fix) | local | 1 passed / 1 failed | same shadowing class |
| v33 | (post-fix) | local | INVALID at end | the wrong gate again |
| v34 | (post-fix) | local | INVALID at end | the wrong gate again |
| v35 | (post-fix) | local | INVALID at end | the wrong gate again |
| v35b | (post-fix) | local | INVALID at start | the wrong gate again |
| v36 | 29eab815f | local | INVALID at start | the wrong gate again |
| v37 | 1a785339b | local | 10 passed / 27 failed | the recreate 307 bug + the gate |
| v38 | (pre-I44-2) | stale image | 27 failed + bash syntax error at line 691 | INVALID — stale rig file with a quote bug |
| v39 | (pre-I44-2) | local | 10 passed / 27 failed | the recreate 307 bug |
| v40 | (post-fix) | local | INVALID at start | the wrong gate again |
| v41 | (post-I44-2) | local | 10 passed / 27 failed | the boot-seeding refusal (I45-1, fixed at f5825d3a) + the recreate 307 |
| v42 | f5825d3a5 | local | 10 passed / 27 failed | the boot-seeding refusal (the product fix hadn't landed — f5825d3a changed only tests) |
| v43 | 4a471d5f4 | local | early exit | upsert_stmt NameError (the policy removal cut it; fixed at 47f0b397f) |
| v44 | 47f0b397f | local | 40 passed / 2 failed | GREEN except 4.9/19 (the I38-3 no-handle refusal — fixed at 22f44cb80); dirty tree at run time (I36-5) |
| v45 | 22f44cb80 | local | 42 passed / 0 failed | GREEN (the I49 resolution verified end-to-end) |
| v46 | d5c7ad337 | local | 42 passed / 0 failed | GREEN but the tree was dirty (I36-5) — superseded by v48 |
| v47 | d5c7ad337 | local | terminated early | INVALID — dirty tree (I36-5), killed to re-run clean |
| **v48** | **49566964a** | **sha256:bf3557da…3cf** | **42 passed / 0 failed, rig_exit=0** | GREEN at its head, but superseded — product code changed after (I53/I54 fixes) |
| v49 | 990445356 | local | 44 passed / 0 failed | GREEN at its head (checks 28/29 debut); superseded — startup.sh changed after (a0e5bf18) |
| v50 | d6d4cbaf8 | local | 44 passed / 0 failed | GREEN at its head (the I44-3 probes debut); superseded — product code changed after (S-4/S-5 rewrites) |
| v51/v51b | de52884d0 | local | 44 passed / 0 failed (28b FAIL — the ownership gap, fixed at 5fab94ea9) | mixed |
| v53 | d5c7ad337-image (stale code) | local | 44 passed / 1 failed (28b) | the working-tree fixes were uncommitted — the image built from the committed head; the fixes landed at 0cf4b23e2 after |
| v56 | ef94b3d82 | rig sha 11a1a3f2… (image: local, built from ef94b3d8) | 44 passed / 1 failed (28b) | the landlock parent fix NOT in this image (landed fc7dd296a); the base.py lstat fix ran before the dir existed (FileNotFoundError swallowed) — 28b's entry persisted. **Reconciled: the fix not in image.** |
| v58 | fc7dd296a | rig sha 11a1a3f2… = git show fc7dd296:smoke_test.sh | **45 passed / 0 failed, rig_exit=0** | **GREEN — interim evidence accepted by the reviewer (Interim-61); 28b passes for the first time, confirming the I60-1 diagnosis** |
| v59 | 17df2d905-image (pre-move code) | local | exit 3 at boot | ensure_agent_dir in function_sets crashed the schema generator; fixed by moving to letta/helpers (b1cb9bdb0) |
| v60 | b1cb9bdb0843 | sha256:c4871063…d596 | PASS=45 FAIL=0 SKIP=0 INVALID=0 | GREEN at its head but superseded — the Interim-64 R-1/R-2/R-3 product fixes landed after (2986ed55b) |
| v61 | 2986ed55bcb7 | sha256:377c3458…b9a | PASS=46 FAIL=0 SKIP=0 (expected 46) | GREEN at its head but superseded — the I60-6/I60-3 additions (2c44a5d06) changed the rig script |
| v62 | 2c44a5d06abc | sha256:9e5b1fb3…f460 | PASS=46 FAIL=0 SKIP=0 | GREEN at its head but superseded — the I66 canaries + I66-4 product code landed after (a28b3c0c3) |
| v63 | a28b3c0c3 | local | 45 passed / 1 failed (check 19) | check 19 flaked — the model emitted nothing (probes OK); confirmed one-off by v64 |
| **v64** | **a28b3c0c3a814** | **local (same image as v63)** | **PASS=46 FAIL=0 SKIP=0 (expected 46), rig_exit=0** | **GREEN — the release-head evidence run** (check 19 passes; clean tracked tree; probes OK both ends; 28a/28b/28c all pass) |

**The "foreign workload" withdrawals (I44-1):** the v29/v33/v26b
"foreign workload" explanations are withdrawn — the llama-server process
matched by the gate was ollama's spawn for the rig's own nemotron model.
Claim mismatches #13 and #14 cover the false statements. The v26b 17
failures are **unexplained** until a run at the current head passes
those checks (v48 does).

**The parent-process claim:** the reviewer asked for `ps -o pid,ppid,comm`
output. On re-check, the llama-server's PPID chain runs through the
Ollama app (the rig's ollama calls spawn it), NOT the letta server — the
earlier "parent is the letta server" claim was also wrong and is
withdrawn.


## Release notes: the two required lines (maintainer, 2026-11-29)

These appear verbatim in `plans/V016_41_CONSUMER_NOTICE.md`:

- Network-enabled tools' port restrictions were not enforced before v0.16.41 (Landlock net-rule struct order); fixed.
- **Single-container setup:** if you run the single-container image without a named volume for the database (`/var/lib/postgresql/data`), rebuilding the container starts with an empty database, and existing agents and data are lost. Mount named volumes at both `/var/lib/postgresql/data` and `/data/letta` (for example, `- pgdata:/var/lib/postgresql/data` and `- letta:/data/letta` under the service's `volumes:`), or use `compose.yaml`, which runs Postgres as a separate service with persistent storage.


## I12-11 (rewritten 2026-11-29): mirrors the reviewer's acceptance list

This table mirrors the acceptance list (review issue #1, comment 7258313171) item by item. It replaces the earlier REV 4 table, whose "DONE" marks weren't backed by the current acceptance criteria. Where the two differ, **the acceptance list is authoritative.** Items that can only be done at the final head (I65-4, EVID) are recorded there, and in the evidence comments posted by `scripts/smoke/post_evidence.sh`, not here.

| ID | Status | Evidence |
|---|---|---|
| P-1 tool_calling_mode kept through re-validation | CLOSED | 971f9a6e (test) + 9b53cdcd (fix); live check 19 prompt-mode PASS |
| UPG-1 legacy stored sandbox_dir | CLOSED | 7336aa67 (test) + f2b61961 (fix); live upg3 7/7 PASS |
| RN-1 port-restrictions line | in the notice | `plans/V016_41_CONSUMER_NOTICE.md` + the section above |
| RN-2 single-container database line | in the notice | `plans/V016_41_CONSUMER_NOTICE.md` + the section above |
| SSRF fetch_webpage refusals (I71-6) | CLOSED | rig check 23b 3/3 PASS, run v77 (script-posted) |
| UPG upgrade witness | CLOSED | `upg_witness.sh` v2 (96b96a74); upg3 7/7 PASS (script-posted); wording revert a685349b |
| R-1 staged multi-link files not promoted | CLOSED | tests e040fe67; fix 2986ed55 |
| R-2 fallbacks never read outside the agent dir | CLOSED | reviewer test T-1 v2; fix b9f96f59 |
| R-2b download serves from a checked descriptor | CLOSED | cee41641 + 9769384a |
| R-3 list hides symlinks | CLOSED | tests e040fe67; fix 2986ed55 |
| R-4 reads never create the agent dir | CLOSED | 657ad119 (test) + b690d1c6 (fix) |
| I72-1 pinned HTTPS keeps the hostname for SNI | CLOSED | reviewer test T-2 |
| I71-1 / I71-2 / I75-1 INVALID accounting and gate | CLOSED | 7eb10844 + 98e85ee7 and follow-ups |
| I79-1 fallback line splitting | CLOSED | reviewer test T-5b |
| I70-1 checks 17/19/20 classified from tool calls | CLOSED | live run v74 |
| I62-1 / I62-2 / TestI602 | CLOSED | tests b263bc12 / 66cd8f67 |
| I62-4 bad stored config refused, repairable, deletable | CLOSED | live check 30, six PASS (v74) |
| I67-2 | CLOSED (superseded by T-2) | |
| C-1 / C-2 Postgres password lives with the database; named errors | CLOSED | witness `pg_password_witness.sh` (f212f543, v2 795551f3); fix 82f74e84; red PASS=8 FAIL=9, green PASS=17 |
| C-3 user-set model settings kept through the R2S-1 rebuild | CLOSED | c58b1282 (test) + 2dee28a6 (fix) |
| C-4 agent import without an embedding; named refusals for unknown handles | CLOSED | e5096f79 (test) + 36ddd185 (fix) |
| S-F4 / S-F1 network tools fail closed at any ABI; wrapper isolated from the tool env | CLOSED (code) | 9e845092 (test; v2 in the commit just before this one) + 79ec04e9 (fix); the live check is the rig at the final head |
| NOTICE consumer-notice corrections | CLOSED (17cc8843), updated in this commit for the re-review | `plans/V016_41_CONSUMER_NOTICE.md` |
| RR-1 venv-mode wrapper interpreter; opt-in values; pip requirement validation | CLOSED | 66d0e9e2 (test) + cb14b4f9 (fix); red 28 failed / 3 passed, green 31 passed |
| RR-2 import embedder from the server config; import keeps model settings; validator-injected values | CLOSED | cc2d2750 (tests) + 7893dd83 (fix); red 4 failed / 19 passed, green 23 passed |
| RR-3 imported folders get the server embedding config; archive-like pip requirements refused; injected-value rule; return_logprobs a user setting | CLOSED | commits J (tests) + K (fix) before this one; red 16 failed / 22 passed, green 38 passed |
| RR-4 use_venv refused (maintainer decision, 2026-11-29 22:21 PT): Landlock and LOCAL tool runs, recreate-venv route, startup; archive names with extras refused | CLOSED | commits M (test) + N (fix) before this one |
| I65-4 self-test as root at the final head | at the final head | the evidence comment for that run |
| EVID clean-tree run at the final head | at the final head | the evidence comment for that run |
| TBL this table | this commit | |

**Deferred by the maintainer (2026-11-28):** I54-3 (the rest: the `server_hostname` assertion and the >5 MB test), I55-5, I52-5.
