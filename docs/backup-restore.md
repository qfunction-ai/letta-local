# Backing up and restoring LettaLocal

LettaLocal keeps state in three places. A backup needs all three.

| What | Where | Notes |
|---|---|---|
| The database | The image's internal Postgres: `/var/lib/postgresql/data` in the container. An external Postgres: wherever `LETTA_PG_URI` points. | Agents, memory, messages, tools, providers, policies, and secrets (stored encrypted — since v0.16.44 an encryption key is required). |
| The data directory | `/data/letta` in the container | Agent files, the tool execution directory and logs. With the internal Postgres, also `pg_password`, the generated database password (a copy also lives in the database directory). Holds `keys/` too — see below. |
| The encryption key | In the single-container image: `/data/letta/keys/encryption_key`, generated on first boot. Everywhere else: `LETTA_ENCRYPTION_KEY` (or the file named by `LETTA_ENCRYPTION_KEY_FILE`) in your deployment's secret store. | **Back up `keys/` as a separate artefact** — see below. Without the key, the secrets in a restored database can't be decrypted. Back it up with the same care as the data, and restore with the same key. |

Put both directories on volumes. A container whose database directory isn't on a volume loses its data when it's recreated.

## The encryption key

Since v0.16.44 an encryption key is required: without one the server refuses to start and secrets are refused at the API. Where the key comes from, in resolution order:

1. `LETTA_ENCRYPTION_KEY` in the environment;
2. the file named by `LETTA_ENCRYPTION_KEY_FILE`;
3. in the single-container image, the generated file `/data/letta/keys/encryption_key` (created on first boot, mode 0600 inside a 0700 directory, owned by root, and reused on every later boot — never replaced).

Compose and external-database users must set `LETTA_ENCRYPTION_KEY`; the image generates what they would otherwise have to manage. Never put the key and the data in the same archive: one stolen file must not hold both.

## Back up `keys/` separately

The data archive excludes the key directory (`tar --exclude=./keys`), and `keys/` is archived on its own — with the image's GNU tar, exactly as the witness does (BusyBox tar in other images behaves differently):

```bash
# the key tarball (separate artefact):
docker run --rm --entrypoint sh -v <data-volume>:/v:ro -v "$PWD":/b <image> -c "tar czf /b/keys.tgz -C /v ./keys"
```

Keep `keys.tgz` wherever you keep `LETTA_ENCRYPTION_KEY` — a credential store, not the backups shelf. Restore puts the directory back at mode 0700 and the file at 0600, owned by root, in the same `docker run` form:

```bash
docker run --rm --entrypoint sh -v <data-volume>:/v -v "$PWD":/b:ro <image> \
  -c "tar xzpf /b/keys.tgz -C /v ./keys && chmod 700 /v/keys && chmod 600 /v/keys/encryption_key && chown root:root /v/keys /v/keys/encryption_key"
```

## Internal Postgres (the image's default)

Back up with the stack stopped, so the database files are consistent (the image's GNU tar, as the witness uses):

```bash
# the compose service is named letta_server (letta_db for the database);
# older forks named it letta — use the name your compose file defines
docker compose stop letta_server
for v in <data-volume> <pgdata-volume>; do
  docker run --rm --entrypoint sh -v "$v":/v:ro -v "$PWD":/b <image> -c "tar czf /b/$(basename "$v").tgz --exclude='./keys' -C /v ."
done
docker run --rm --entrypoint sh -v <data-volume>:/v:ro -v "$PWD":/b <image> -c "tar czf /b/keys.tgz -C /v ./keys"
docker compose start letta_server
```

You now hold three archives: the data volume (without `keys/`), the Postgres volume, and `keys.tgz`. Also record the image you were running (`docker image inspect --format '{{.Id}}' <image>`).

To restore, create empty volumes, untar into them preserving ownership (`tar xzpf`), restore `keys/` back into the data volume at mode 0700 (directory) and 0600 (file) owned by root, and start the **same image version**. Do **not** set `LETTA_ENCRYPTION_KEY` when restoring an image install whose `keys/` you restored — the key file is reused as-is. If you do set one, it must hold the **same** key as the file: a different key is a key-resolution refusal, not maintenance mode — the preflight stops with its error code and the container stops with an error naming both key sources. Upgrade afterwards in the usual way: migrations run at startup.

## External Postgres

Use your database's normal backup (`pg_dump -Fc`, or your managed service's snapshots), plus the `/data/letta` volume (without `keys/`), plus `keys.tgz` if you run the image, or your copy of `LETTA_ENCRYPTION_KEY`. On restore into a database that already holds rows (an upgrade in place, a failed migration), reset the schema first — drop and recreate the public schema — before `pg_restore`, so the dump's objects land cleanly; then start LettaLocal against the restored database with the same key; migrations run at startup.

## Losing the key

If the key is lost, only the stored secrets are lost: agents, memory, messages, tools and policies are unaffected — they are not encrypted with it. The recovery is:

```bash
docker exec <container> letta deployment key-reset --discard-secrets --yes
```

which discards every stored secret (a dry run without `--yes` prints counts per table/column), writes a fresh key check, and then the secrets are re-entered through the API. Anything still running re-encrypts new writes with the current key.

## Maintenance mode

When the startup preflight cannot converge the stored secrets to the configured key, the container stays up but does not serve agents: `GET /v1/health` answers HTTP 503 with `{"status": "maintenance", "reason": ...}` — `key_mismatch` (the configured key is not the key the database was encrypted with) or `ambiguous_secrets` (values shaped like ciphertext that do not decrypt with the current key: an earlier key's ciphertext, or high-entropy plaintext — they need a decision). This is deliberate: the data is intact, and the container accepts `docker exec … letta …` for recovery. The recovery order:

1. `docker exec <container> letta secrets reencrypt --apply --yes` with the current key — rows that decrypt are marked;
2. only rows that still fail are treated as plaintext: `docker exec <container> letta secrets reencrypt --apply --treat-ambiguous-as-plaintext --yes` (this declares no other key has EVER been used on the database);
3. restart the container, so the preflight writes the key check and the server starts.

## Rolling back to v0.16.43

A v0.16.44 database stores marked ciphertext, which v0.16.43 can read — what it cannot read is the key file. Rolling back therefore means restoring the **pre-upgrade backup, which needs both the data and the key**: the data archives above, plus `keys.tgz` (or the key value for `LETTA_ENCRYPTION_KEY`).

A plain image swap to v0.16.43 is **not supported**: this release adds database migrations (deployment state, security-event scope, principals) that the older release does not know about, so the older image would run against a schema it cannot use. Restore the backup taken before the upgrade instead.

## Tested

`scripts/smoke/backup_witness.sh` runs this procedure end to end against the image. It creates an agent with memory, a file, a policy and an encrypted secret, backs up (the data volumes without `keys/`, and `keys.tgz` separately), wipes every volume, restores (`keys/` back at 0700/0600), and checks that all of it comes back. Since v0.16.44 generation 1 runs with the **generated** key (no `LETTA_ENCRYPTION_KEY`), and the different-key generation expects maintenance mode — HTTP 503, reason `key_mismatch` — rather than handing tools garbage. `BKP_ENV_KEY=1` keeps the older compose variant that sets `LETTA_ENCRYPTION_KEY`. The release evidence records its result.
