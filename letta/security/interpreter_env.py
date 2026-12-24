"""The interpreter-influence environment-key rule, in two families.

Code-loading keys change how an interpreter starts or which code it
loads (PYTHON*, LD_*, DYLD_*, NODE_OPTIONS/NODE_PATH, the native-code
loaders, the resolver/locale tunables, the shell start files,
RES_OPTIONS). They are refused at every write route that stores
sandbox or agent environment variables, and stripped from the tool
environment at spawn time — the spawn strip is authoritative because
it also covers rows stored before the rule.

Egress keys (*_PROXY, the CA-bundle overrides, the Node TLS overrides)
shape outbound connections. Apps still cannot write them anywhere
(the agent-env routes refuse both families), but an ADMIN may put them
on the admin-only sandbox-config env vars so granted tools get working
egress behind a corporate proxy or a TLS-inspecting CA; the server's
own allowlisted SSL_CERT_FILE/SSL_CERT_DIR likewise reach the tool.
Egress keys are stripped from the agent's own env layer at spawn and
from any stored row written before this split.
"""

import fnmatch

from letta.errors import LettaInvalidArgumentError

# case-insensitive. Egress keys shape outbound connections (the proxy
# family is *_PROXY: ALL_PROXY/NO_PROXY included); an admin may set them
# on the admin-only sandbox-config env, an app may not set them anywhere.
EGRESS_ENV_PATTERNS = (
    "*_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "CURL_HOME",
    "AWS_CA_BUNDLE",
    "GRPC_DEFAULT_SSL_ROOTS_FILE_PATH",
    "XDG_CONFIG_HOME",
    "AWS_ENDPOINT_URL*",
)

# code-loading: everything in the rule except the egress family
CODE_LOADING_ENV_PATTERNS = (
    "PYTHON*",
    "LD_*",
    "DYLD_*",
    "NODE_OPTIONS",
    "NODE_PATH",
    "NODE_TLS_REJECT_UNAUTHORIZED",
    "SSLKEYLOGFILE",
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
    "BASH_FUNC_*",
)

# the full rule = both families (the name the earlier code imports)
INTERPRETER_ENV_PATTERNS = CODE_LOADING_ENV_PATTERNS + EGRESS_ENV_PATTERNS


from letta.security.server_credentials import CREDENTIAL_ENV_NAMES


def _matches(key, patterns) -> bool:
    if not isinstance(key, str):
        return False
    return any(fnmatch.fnmatch(key.upper(), pat) for pat in patterns)


def credential_env_dropped_keys(env: dict) -> list:
    """The server-credential variable names (LETTA_API_KEY,
    LETTA_SECRET_API_KEY): refused at write time and stripped at run time
    on every layer — a sandboxed tool must never see a key that lets it
    act as the server."""
    return sorted(k for k in env if k.upper() in CREDENTIAL_ENV_NAMES)


def is_code_loading_env_key(key) -> bool:
    return _matches(key, CODE_LOADING_ENV_PATTERNS)


def is_egress_env_key(key) -> bool:
    return _matches(key, EGRESS_ENV_PATTERNS)


def is_interpreter_env_key(key) -> bool:
    return _matches(key, INTERPRETER_ENV_PATTERNS)


def code_loading_env_dropped_keys(env: dict) -> list:
    """The keys of `env` in the code-loading family, sorted."""
    return sorted(k for k in env if is_code_loading_env_key(k))


def egress_env_dropped_keys(env: dict) -> list:
    """The keys of `env` in the egress family, sorted."""
    return sorted(k for k in env if is_egress_env_key(k))


def interpreter_env_dropped_keys(env: dict) -> list:
    """The keys of `env` matching the full rule, sorted."""
    return sorted(k for k in env if is_interpreter_env_key(k))


def refuse_interpreter_env_key(key) -> None:
    """Raise the named 400 for a refused key name (both families)."""
    if is_interpreter_env_key(key):
        raise InterpreterEnvKeyRefusedError(key)


def refuse_code_loading_env_key(key) -> None:
    """Raise the named 400 for a code-loading key name only: the
    admin-only sandbox-config env accepts egress keys (a corporate
    proxy or a TLS-inspecting CA for granted tools), never a
    code-loading key."""
    if is_code_loading_env_key(key):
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
                "*_PROXY, and the CA-bundle overrides are not permitted here: proxy and CA "
                "settings for tools go on the admin-only sandbox-config environment)."
            ),
        )
