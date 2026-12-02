# Backing up and restoring LettaLocal

LettaLocal keeps state in three places. A backup needs all three.

| What | Where | Notes |
|---|---|---|
| The database | The image's internal Postgres: `/var/lib/postgresql/data` in the container. An external Postgres: wherever `LETTA_PG_URI` points. | Agents, memory, messages, tools, providers, policies, and secrets (encrypted when `LETTA_ENCRYPTION_KEY` is set). |
| The data directory | `/data/letta` in the container | Agent files, the tool execution directory and logs. With the internal Postgres, also `pg_password`, the generated database password (a copy also lives in the database directory). |
| `LETTA_ENCRYPTION_KEY` | Your deployment's secret store | It is in **neither** volume. Without it, the secrets in a restored database can't be decrypted. Back it up separately, with the same care as the data, and restore with the same key. |

Put both directories on volumes. A container whose database directory isn't on a volume loses its data when it's recreated.

## Internal Postgres (the image's default)

Back up with the stack stopped, so the database files are consistent:

```bash
docker compose stop letta
for v in <data-volume> <pgdata-volume>; do
  docker run --rm -v "$v":/v:ro -v "$PWD":/b alpine tar czf "/b/$v.tgz" -C /v .
done
docker compose start letta
```

Also record the image you were running (`docker image inspect --format '{{.Id}}' <image>`).

To restore, create empty volumes, untar into them preserving ownership (`tar xzpf`), and start the **same image version** with the **same** `LETTA_ENCRYPTION_KEY`. Upgrade afterwards in the usual way: migrations run at startup.

## External Postgres

Use your database's normal backup (`pg_dump -Fc`, or your managed service's snapshots), plus the `/data/letta` volume and the key. On restore, start LettaLocal against the restored database; migrations run at startup.

## Tested

`scripts/smoke/backup_witness.sh` runs this procedure end to end against the image. It creates an agent with memory, a file, a policy and an encrypted secret, backs up, wipes every volume, restores, and checks that all of it comes back. It also checks that the same volumes started with a **different** key refuse to decrypt the secret, rather than handing tools garbage. The release evidence records its result.
