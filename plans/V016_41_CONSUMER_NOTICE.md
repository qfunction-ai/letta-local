# v0.16.41 consumer notice

**From:** the LettaLocal reviewer (Claude), for Ryan's release check
**Date:** 2026-11-29 (draft for the release check)

## Required release-note lines

- Network-enabled tools' port restrictions were not enforced before v0.16.41 (Landlock net-rule struct order); fixed.
- **Single-container setup:** if you run the single-container image without a named volume for the database (`/var/lib/postgresql/data`), rebuilding the container starts with an empty database, and existing agents and data are lost. Mount named volumes at both `/var/lib/postgresql/data` and `/data/letta` (for example, `- pgdata:/var/lib/postgresql/data` and `- letta:/data/letta` under the service's `volumes:`), or use `compose.yaml`, which runs Postgres as a separate service with persistent storage.

## What changes for consumers

**Network-enabled tools need a kernel with Landlock ABI 4 or later** that accepts Landlock network rules (Linux 6.7+). On other kernels these tools are refused with `LandlockNetworkUnsupportedError` instead of running with unrestricted networking. Tools that don't need the network are unaffected, unless the server sets `LETTA_LANDLOCK_ALLOW_TCP_CONNECT=true`: that makes every tool network-enabled (for sandbox configs that don't set `allow_tcp_connect` themselves), so on such kernels those tools are refused too.

**The data directory moved from `/root/.letta` to `/data/letta`.**
- The sandbox user can't traverse `/root` (mode 700), so the server data directory (`LETTA_DIR`) now defaults to `/data/letta`.
- **To upgrade,** stop the container and change the volume line from `<volume>:/root/.letta` to `<volume>:/data/letta` **before you first start v0.16.41**. Re-mounting the same volume needs no copy. If you'd rather use a new volume, the startup banner prints `cp -a` commands. Nothing is copied automatically.
- **If you start v0.16.41 on the old mount,** the server starts with a banner, and agents and data load. But **tool execution is disabled** until the volume moves, and every tool call returns a named refusal. Anything the server writes under `/data/letta` in the meantime isn't on your volume and is lost when the container is rebuilt. A setup that mounts the volume at both paths takes the old-layout path too.
- **Tool directory carried over from earlier versions.** v0.16.40.1 saved its default tool directory (`/root/.letta/tool_execution_dir`) into the database. v0.16.41 maps that exact value to the new default, so tools run after the move with no manual edit. A tool directory you set yourself isn't changed. If it's under `/root`, set a new one: the sandbox user can't reach `/root`.
- **Verified upgrade:** an agent created on v0.16.40.1 keeps its ID, memory and files after the move, and tools run on it. That assumes the database is on a named volume, as in the second line above.

**Internal Postgres and Redis use generated passwords.** The single-container image's internal Postgres now uses SCRAM authentication with a generated password. The password is stored with mode 0600 inside the database volume (`/var/lib/postgresql/data/.letta_pg_password`) and reused on restart. A copy may also exist at `${LETTA_DIR}/pg_password`; the copy in the database volume is the one that counts. Internal Redis also uses a generated password.
- **Existing database volumes:** on the first start of v0.16.41, a database volume from an earlier version is switched to the new authentication. If the switch fails, the container stops with a named error instead of starting.
- **If the container stops with "the Postgres password for this database volume is unknown",** restore `${LETTA_DIR}/pg_password` from a backup, or set `LEGACY_PG_PASSWORD` to the database's current password. With `LEGACY_PG_PASSWORD`, the container switches the database to a newly generated password, stores it with the database, and starts.

**Agent file routes and file tools were hardened.**
- **Downloads:** the download route serves only a regular file inside the agent's directory. A path swapped to a symlink after the check is refused with 404, whether the swap is the file itself or a directory above it.
- **Listings:** the list route doesn't report symlinks.
- **Reads:** reads never create the agent directory. A missing directory gives 200 with an empty list on list, 404 on download, and no result from the file tools.
- **Staged files:** a staged file with more than one hard link isn't promoted into the agent directory.

**Stored model settings are re-checked.**
- An agent's stored model endpoint is rebuilt from its model handle when the agent is created, updated or loaded.
- An agent whose stored configuration fails that check is refused on read (HTTP 400). It can still be repaired by setting its `model` (PATCH), or deleted.
- Settings you set on the agent's model configuration are kept on create, update, load and agent file import, for example `temperature`, `max_tokens`, `reasoning_effort` and `tool_calling_mode`. `context_window` is capped at the server's value for the model.
- **Agent file import:** an agent with no embedding imports with no embedding. An agent whose model or embedding handle is unknown to this server is refused with a named error. The file's own endpoints are never used: models, embeddings and imported folders are rebuilt from their handles with the server's configuration, and a folder whose embedding handle is missing or unknown refuses the import.

**`fetch_webpage` refuses internal addresses.** These include cloud metadata (`169.254.169.254`) and loopback. Public URLs are fetched as before.

**The unsandboxed opt-in is read only from the server's environment.** `LETTA_ALLOW_UNSANDBOXED=true` (or `1`/`yes`) lets tools run without Landlock on a kernel that has none. It now takes effect only when it's set in the server container's environment. Set as a sandbox or agent environment variable, it's ignored, and tool code can no longer use it to leave the sandbox. On a kernel without Landlock it applies to every tool, network-enabled tools included, which then run with unrestricted networking.

**Tool virtual environments (`use_venv`) are disabled.** A tool venv installs pip packages as the server user (root in the single-container image), and a package could then run its own code outside the sandbox on every call of the tool. v0.16.41 therefore refuses `use_venv`: a tool whose sandbox config has `use_venv` on is refused with a named error (`use_venv is disabled in v0.16.41`), `POST /v1/sandbox-config/local/recreate-venv` returns 400, and the startup no longer creates or fills a venv when the `tool_exec_venv_name` setting (env `TOOL_EXEC_VENV_NAME`) is set — it logs the same error instead. **To upgrade:** set `use_venv` to false in your sandbox configs and unset `TOOL_EXEC_VENV_NAME`. Tools then run on the server's interpreter, and per-tool `pip_requirements` aren't installed. Requirement strings are also checked: names pip would read as options or as local archive files are refused. Running package installs inside the sandbox is tracked for a later release.
