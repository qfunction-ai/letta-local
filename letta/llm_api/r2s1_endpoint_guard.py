"""R2S-1/I38-1 (F-4): client-side routing validation.

The provider clients attach a server-held key to
base_url=llm_config.model_endpoint. If an attacker-controlled config
reaches the client, the key goes to the attacker's URL. This guard
refuses the call when the endpoint doesn't EXACTLY match the provider's
configured base URL — parsed with urlsplit, compared on scheme/hostname/
port with no userinfo, and the path on a segment boundary (prefix
startswith is not host validation: "https://api.groq.com/openai@evil"
startswith "https://api.groq.com/openai").
"""

import logging
from urllib.parse import urlsplit

logger = logging.getLogger("Letta.security")

# Provider -> (env setting name, default base URL). The env setting is the
# server's configured base URL for that provider (operator may point it at
# an approved proxy); the constant is the fallback when unset.
PROVIDER_BASE_URLS = {
    "deepseek": ("deepseek_base_url", "https://api.deepseek.com"),
    "groq": ("groq_base_url", "https://api.groq.com/openai"),
    "fireworks": ("fireworks_base_url", "https://api.fireworks.ai/inference"),
    "minimax": ("minimax_base_url", "https://api.minimax.chat"),
    "baseten": ("baseten_base_url", "https://inference.baseten.co"),
    "zai": ("zai_base_url", "https://api.z.ai/api"),
}


def _expected_url(provider_hint: str) -> str | None:
    """The server-configured base URL for the provider, or the built-in
    default when the setting is unset. Reads model_settings lazily so the
    guard doesn't import settings at module load."""
    entry = PROVIDER_BASE_URLS.get(provider_hint)
    if not entry:
        return None
    env_name, default = entry
    try:
        from letta.settings import model_settings

        configured = getattr(model_settings, env_name, None)
        return configured or default
    except Exception:
        return default


def _parse(url: str):
    parts = urlsplit(url)
    return {
        "scheme": parts.scheme.lower(),
        "hostname": (parts.hostname or "").lower(),
        "port": parts.port,
        "username": parts.username,
        "password": parts.password,
        "path": parts.path or "",
    }


def _url_matches(actual: dict, expected: dict) -> bool:
    if actual["scheme"] != "https" or actual["scheme"] != expected["scheme"]:
        return False
    if actual["hostname"] != expected["hostname"]:
        return False
    # no userinfo allowed on the actual URL (user:pass@host tricks)
    if actual["username"] or actual["password"]:
        return False
    # ports: default https = 443 when not explicit
    a_port = actual["port"] or (443 if actual["scheme"] == "https" else None)
    e_port = expected["port"] or (443 if expected["scheme"] == "https" else None)
    if a_port != e_port:
        return False
    # path must match on a SEGMENT boundary: /openai matches /openai and
    # /openai/v1, but not /openai-attacker
    a_path = actual["path"].rstrip("/")
    e_path = expected["path"].rstrip("/")
    if e_path and not (a_path == e_path or a_path.startswith(e_path + "/")):
        return False
    return True


def validate_provider_endpoint(llm_config, provider_hint: str | None = None) -> None:
    """Refuse the request if llm_config.model_endpoint doesn't exactly
    match the provider's configured base URL (I38-1).
    I39-1: an unknown hint RAISES — a silently-unprotected client is the
    failure mode this guard exists to prevent."""
    expected_url = _expected_url(provider_hint)
    if expected_url is None:
        raise ValueError(
            f"Unknown provider hint '{provider_hint}' — the endpoint guard has no "
            "configured base URL for it. Add the provider to PROVIDER_BASE_URLS "
            "(I39-1: silent no-op guards are forbidden)."
        )
    actual = _parse(getattr(llm_config, "model_endpoint", None) or "")
    expected = _parse(expected_url)
    if not _url_matches(actual, expected):
        raise ValueError(
            f"Refused (R2S-1/I38-1): {provider_hint} client would send the server-held key to "
            f"'{getattr(llm_config, 'model_endpoint', None)}' which does not match the "
            f"provider's configured base URL '{expected_url}'. The endpoint must be the "
            "server-configured value."
        )
