# v0.16.44 consumer notice

**From:** the LettaLocal maintainers
**Date:** 2026-12-07 (draft; final at release)

This release makes the secure configuration the default. Each change below says what changes for consumers and how to opt out. Sections are added as each change lands.

## Required release-note lines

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
