# v0.16.41 consumer notice

**From:** the LettaLocal reviewer (Claude), for Ryan's release check
**Date:** 2026-11-29 (draft for the release check)

## Required release-note lines

- Network-enabled tools' port restrictions were not enforced before v0.16.41 (Landlock net-rule struct order); fixed.
- **Single-container setup:** if you run the single-container image without a named volume for the database (`/var/lib/postgresql/data`), rebuilding the container starts with an empty database, and existing agents and data are lost. Mount a named volume at that path (for example, `- pgdata:/var/lib/postgresql/data` under the service's `volumes:`), or use `compose.yaml`, which runs Postgres as a separate service with persistent storage.

## What changes for consumers

**The data directory moved from `/root/.letta` to `/data/letta`.**
- The sandbox user can't traverse `/root` (mode 700), so the server data directory (`LETTA_DIR`) now defaults to `/data/letta`.
- **To upgrade,** stop the container and change the volume line from `<volume>:/root/.letta` to `<volume>:/data/letta`. Re-mounting the same volume needs no copy. If you'd rather use a new volume, the startup banner prints `cp -a` commands. Nothing is copied automatically.
- **If you keep the old mount,** the server starts with a banner, and agents and data load. But **tool execution is disabled** until the volume moves, and every tool call returns a named refusal. A setup that mounts the volume at both paths takes the old-layout path too.
- **Tool directory carried over from earlier versions.** v0.16.40.1 saved its default tool directory (`/root/.letta/tool_execution_dir`) into the database. v0.16.41 maps that exact value to the new default, so tools run after the move with no manual edit. A tool directory you set yourself is kept.
- **Verified upgrade:** an agent created on v0.16.40.1 keeps its ID, memory and files after the move, and tools run on it. That assumes the database is on a named volume, as in the second line above.

**Internal Postgres and Redis use generated passwords.** The single-container image's internal Postgres now uses SCRAM authentication with a generated password, stored with mode 0600 at `${LETTA_DIR}/pg_password` and reused on restart. Internal Redis also uses a generated password. A database volume from before v0.16.41 is converged to the new authentication at first boot.

**Agent file routes and file tools were hardened.**
- **Downloads:** the download route serves only a regular file inside the agent's directory. A path swapped to a symlink after the check is refused with 404, whether the swap is the file itself or a directory above it.
- **Listings:** the list route doesn't report symlinks.
- **Reads:** reads never create the agent directory. A missing directory gives 200 with an empty list on list, 404 on download, and no result from the file tools.
- **Staged files:** a staged file with more than one hard link isn't promoted into the agent directory.

**Stored model settings are re-checked.**
- An agent's stored model endpoint is rebuilt from its model handle when the agent is created, updated or loaded.
- An agent whose stored configuration fails that check is refused on read (HTTP 400). It can still be repaired by setting its `model` (PATCH), or deleted.
- A user-set `tool_calling_mode` (for example `prompt`) is kept.

**`fetch_webpage` refuses internal addresses.** These include cloud metadata (`169.254.169.254`) and loopback. Public URLs are fetched as before.
