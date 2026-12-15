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

### The image ships no default database password

The image no longer carries a default database password in its
environment. Single-container installs generate one on first boot and
keep it on the volume, exactly as before. Anyone who relied on the old
default must pass their own database password.
