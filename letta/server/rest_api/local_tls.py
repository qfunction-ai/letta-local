"""Key and certificate for LOCAL_HTTPS / --localhttps (v0.16.42 S-15).

The image no longer ships certs/ (.dockerignore): the repository's localhost key is public, so a server
using it has no private key at all. A checkout keeps working with its certs/ files; in a container the
operator mounts their own pair and points LETTA_SSL_KEYFILE / LETTA_SSL_CERTFILE at it. Missing files stop
the server with a named error instead of serving a well-known key.
"""

import os

DEFAULT_KEYFILE = "certs/localhost-key.pem"
DEFAULT_CERTFILE = "certs/localhost.pem"


class LocalTLSConfigError(RuntimeError):
    pass


def local_tls_paths(environ=None):
    env = os.environ if environ is None else environ
    keyfile = env.get("LETTA_SSL_KEYFILE") or DEFAULT_KEYFILE
    certfile = env.get("LETTA_SSL_CERTFILE") or DEFAULT_CERTFILE
    missing = [p for p in (keyfile, certfile) if not os.path.isfile(p)]
    if missing:
        raise LocalTLSConfigError(
            f"LOCAL_HTTPS is on but the TLS file(s) {', '.join(missing)} don't exist. The image doesn't ship a key "
            "(v0.16.42 S-15): mount your own key and certificate and set LETTA_SSL_KEYFILE and LETTA_SSL_CERTFILE."
        )
    return keyfile, certfile
