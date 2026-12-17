# v0.16.45 consumer notice

**From:** the LettaLocal maintainers
**Date:** 2026-12-15

## What changes for consumers

### Python floor for installs from source

Installing from source now requires Python 3.11.5 or later: the
dependency lock carries versions that no longer support older 3.11
patch releases. The published image is unaffected.

### The desktop and external-tools extras move to LangChain 1.x

The optional `external-tools` and `desktop` extras now install LangChain
1.x, so LangChain-based tool code written against the 0.3 interfaces may
need updating. The published image does not include these extras.

### The image no longer ships npm, npx or corepack

The published image keeps node but removes its package managers — npm,
npx and corepack — because their bundled dependency trees cannot take the
published vulnerability fixes. Stdio MCP servers configured with `npx`
will not start in this image (stdio MCP itself remains off by default).
`uvx` and servers launched with an absolute command still work. Anyone
who needs npm-launched tools can build a derived image on top of this
one and add them back. Creating a stdio MCP server whose command cannot
start now answers 400 and stores nothing.

### The image ships no default database password

The image no longer carries a default database password in its
environment. Single-container installs generate one on first boot and
keep it on the volume, exactly as before. Anyone who relied on the old
default must pass their own database password.

### The image's account tools and bundled collector are current

The base image's account tools and the bundled OpenTelemetry Collector
are updated to current fixed releases; the collector is now 0.167.0.
In 0.16.44 the ClickHouse and SigNoz telemetry export modes did not
start; they work again in this release.

## MCP

- MCP now goes through `fastmcp-slim` 3.x (the same client interface; the server framework is no longer installed).
- Existing MCP OAuth connections must be authorised again once, after which they're bound to their authorization server.
- An MCP server whose authorization server publishes no OAuth metadata can no longer be connected with OAuth.
