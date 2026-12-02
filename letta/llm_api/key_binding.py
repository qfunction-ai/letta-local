"""Bind server-held provider keys to server-configured endpoints (v0.16.42 K-1).

A server-held key for provider P is attached only when the request URL matches
P's base URL as the server's own settings configure it. A URL that matches a
server-configured endpoint of a keyless local server (Ollama, LM Studio, vLLM,
...) or of another provider gets a placeholder key, never P's key. Any other
URL is refused. A BYOK config uses only its own key, and an empty BYOK key is
refused rather than replaced. Base URLs stored in the database never count.
"""

import re
from urllib.parse import urlsplit

PLACEHOLDER_KEY = "DUMMY_API_KEY"

# provider -> (key setting, base-URL setting or None, default base URL or None).
# Defaults must equal the provider schema defaults (letta/schemas/providers/).
SERVER_PROVIDERS = {
    "openai": ("openai_api_key", "openai_api_base", "https://api.openai.com/v1"),
    "openrouter": ("openrouter_api_key", None, "https://openrouter.ai/api/v1"),
    "anthropic": ("anthropic_api_key", None, "https://api.anthropic.com/v1"),
    "deepseek": ("deepseek_api_key", None, "https://api.deepseek.com/v1"),
    "groq": ("groq_api_key", None, "https://api.groq.com/openai/v1"),
    "fireworks": ("fireworks_api_key", "fireworks_api_base", "https://api.fireworks.ai/inference/v1"),
    "xai": ("xai_api_key", None, "https://api.x.ai/v1"),
    "zai": ("zai_api_key", "zai_base_url", "https://api.z.ai/api/paas/v4/"),
    "minimax": ("minimax_api_key", None, "https://api.minimax.io/anthropic"),
    "baseten": ("baseten_api_key", None, "https://inference.baseten.co/v1"),
    "together": ("together_api_key", None, "https://api.together.xyz/v1"),
    "azure": ("azure_api_key", "azure_base_url", None),
    "vllm": ("vllm_api_key", "vllm_api_base", None),
}

# Server settings naming keyless local servers. Requests to these get the placeholder key.
KEYLESS_URL_SETTINGS = (
    "ollama_base_url",
    "lmstudio_base_url",
    "sglang_api_base",
    "localai_base_url",
    "llamacpp_base_url",
    "llamafile_base_url",
    "mlx_base_url",
    "openai_compatible_base_url",
)


# Provider-owned hosts outside a provider's base URL (v0.16.42 K-1b.2). Baseten custom deployments
# are served from https://model-<id>.api.baseten.co/..., a Baseten host, so the Baseten key may go there.
PROVIDER_HOSTS = {
    "baseten": re.compile(r"model-[a-z0-9]{1,64}\.api\.baseten\.co"),
}


class KeyBindingRefused(ValueError):
    """The request would send a credential to an endpoint the server didn't configure."""


def _settings():
    from letta.settings import model_settings

    return model_settings


def server_base_url(provider):
    entry = SERVER_PROVIDERS.get(provider)
    if entry is None:
        return None
    _, base_setting, default = entry
    configured = getattr(_settings(), base_setting, None) if base_setting else None
    return configured or default


def _server_key(provider):
    key_setting = SERVER_PROVIDERS[provider][0]
    key = getattr(_settings(), key_setting, None)
    # SecretStr settings unwrap to their value: the key goes out as Bearer <value>.
    return key.get_secret_value() if hasattr(key, "get_secret_value") else (key or None)


def _server_configured_urls():
    s = _settings()
    urls = [getattr(s, name, None) for name in KEYLESS_URL_SETTINGS]
    urls += [server_base_url(p) for p in SERVER_PROVIDERS]
    return [u for u in urls if u]


def _parts(url):
    p = urlsplit(url or "")
    scheme = p.scheme.lower()
    try:
        port = p.port
    except ValueError:
        return None
    if scheme not in ("http", "https") or not p.hostname:
        return None
    return {
        "scheme": scheme,
        "host": p.hostname.lower(),
        "port": port or (443 if scheme == "https" else 80),
        "userinfo": p.username is not None or p.password is not None,
        "path": (p.path or "").rstrip("/"),
    }


def url_matches_base(url, base):
    """True when url is base or a path below it: same scheme, host and port, no userinfo,
    and the path on a segment boundary (/v1 matches /v1 and /v1/x, not /v1-x)."""
    a, b = _parts(url), _parts(base)
    if a is None or b is None or a["userinfo"]:
        return False
    if (a["scheme"], a["host"], a["port"]) != (b["scheme"], b["host"], b["port"]):
        return False
    return not b["path"] or a["path"] == b["path"] or a["path"].startswith(b["path"] + "/")


def _owned_host(url, pattern):
    """True when url is https on port 443, has no userinfo, and its host fully matches pattern."""
    a = _parts(url)
    if a is None or a["userinfo"] or a["scheme"] != "https" or a["port"] != 443:
        return False
    return pattern.fullmatch(a["host"]) is not None


def is_server_configured(url):
    """True when url is a server-configured endpoint: a provider's configured base, a keyless local
    server's setting, or a provider-owned host (v0.16.42 K-6, used by the startup report)."""
    if any(url_matches_base(url, u) for u in _server_configured_urls()):
        return True
    return any(_owned_host(url, pattern) for pattern in PROVIDER_HOSTS.values())


def resolve_api_key(provider, url, *, byok=False, byok_key=None):
    """Return the key to send to url for provider, or raise KeyBindingRefused."""
    if byok:
        if not byok_key:
            raise KeyBindingRefused(f"BYOK provider for '{provider}' has no key; the server key is never substituted.")
        return byok_key
    if provider not in SERVER_PROVIDERS:
        raise KeyBindingRefused(f"Unknown provider '{provider}': no server-configured endpoint to bind a key to.")
    base = server_base_url(provider)
    if base and url_matches_base(url, base):
        return _server_key(provider) or PLACEHOLDER_KEY
    pattern = PROVIDER_HOSTS.get(provider)
    if pattern is not None and _owned_host(url, pattern):
        return _server_key(provider) or PLACEHOLDER_KEY
    if any(url_matches_base(url, u) for u in _server_configured_urls()):
        return PLACEHOLDER_KEY
    raise KeyBindingRefused(f"Refused: '{_display_url(url)}' is not a server-configured endpoint for '{provider}'.")


def _display_url(url):
    """The URL for a message: scheme, host, port and path only (a URL can carry credentials in its
    userinfo or query; independent security review L-5)."""
    a = _parts(url)
    if a is None:
        return "<unparsable URL>"
    return f"{a['scheme']}://{a['host']}:{a['port']}{a['path']}"
