"""The interpreter-influence environment-key rule.

These keys change how an interpreter starts or which code it loads
(PYTHON*, LD_*, DYLD_*, NODE_OPTIONS/NODE_PATH, the proxy families and
the CA-bundle overrides). They are refused at every write route that
stores sandbox or agent environment variables, and stripped from the
tool environment at spawn time — the spawn strip is authoritative
because it also covers rows stored before the rule.
"""

import fnmatch

from letta.errors import LettaInvalidArgumentError

# case-insensitive; the proxy family is *_PROXY (ALL_PROXY/NO_PROXY included)
INTERPRETER_ENV_PATTERNS = (
    "PYTHON*",
    "LD_*",
    "DYLD_*",
    "NODE_OPTIONS",
    "NODE_PATH",
    "NODE_EXTRA_CA_CERTS",
    "NODE_TLS_REJECT_UNAUTHORIZED",
    "*_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "SSLKEYLOGFILE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    # native-code loaders: a planted module loads into the first TLS,
    # locale or resolver use, under -I just like the interpreter keys
    "OPENSSL_*",
    "GCONV_PATH",
    "GLIBC_TUNABLES",
    "LOCPATH",
    "NLSPATH",
    "HOSTALIASES",
    "LOCALDOMAIN",
    "RES_OPTIONS",
    # shell start files: executed when a shell initializes
    "BASH_ENV",
    "ENV",
    "SHELLOPTS",
    "BASHOPTS",
)


def is_interpreter_env_key(key) -> bool:
    if not isinstance(key, str):
        return False
    return any(fnmatch.fnmatch(key.upper(), pat) for pat in INTERPRETER_ENV_PATTERNS)


def interpreter_env_dropped_keys(env: dict) -> list:
    """The keys of `env` matching the rule, sorted."""
    return sorted(k for k in env if is_interpreter_env_key(k))


def refuse_interpreter_env_key(key) -> None:
    """Raise the named 400 for a refused key name."""
    if is_interpreter_env_key(key):
        raise InterpreterEnvKeyRefusedError(key)


class InterpreterEnvKeyRefusedError(LettaInvalidArgumentError):
    """A sandbox or agent environment variable whose key is in the
    interpreter-influence families. Maps to a 400 on the API routes."""

    def __init__(self, key: str):
        self.key = key
        super().__init__(
            message=(
                f"Environment variable key {key!r} is refused: it influences how an interpreter "
                "starts or which code it loads (PYTHON*, LD_*, DYLD_*, NODE_OPTIONS/NODE_PATH, "
                "*_PROXY, and the CA-bundle overrides are not permitted in sandbox environments)."
            ),
        )
