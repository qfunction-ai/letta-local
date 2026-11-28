"""R2S-1 (F-4): client-side routing validation.

The provider clients (openai-compatible, deepseek, groq, fireworks,
minimax, baseten, zai) attach a server-held key to
base_url=llm_config.model_endpoint. If an attacker-controlled config
reaches the client, the key goes to the attacker's URL. This guard
refuses the call when the endpoint doesn't match the provider's
configured base URL.
"""

import logging

logger = logging.getLogger("Letta.security")

# Provider -> expected default base URLs (prefix match)
PROVIDER_BASE_URLS = {
    "deepseek": "https://api.deepseek.com",
    "groq": "https://api.groq.com/openai",
    "fireworks": "https://api.fireworks.ai/inference",
    "minimax": "https://api.minimax.chat",
    "baseten": "https://inference.baseten.co",
    "zai": "https://api.z.ai/api",
}


def validate_provider_endpoint(llm_config, provider_hint: str | None = None) -> None:
    """Refuse the request if llm_config.model_endpoint doesn't match the
    provider's configured base URL. provider_hint: the client module's
    provider name (a key into PROVIDER_BASE_URLS). Raises ValueError."""
    if provider_hint is None or provider_hint not in PROVIDER_BASE_URLS:
        return  # unknown provider — no opinion
    expected = PROVIDER_BASE_URLS[provider_hint]
    endpoint = getattr(llm_config, "model_endpoint", None) or ""
    if not endpoint.startswith(expected):
        raise ValueError(
            f"Refused (R2S-1): {provider_hint} client would send the server-held key to "
            f"'{endpoint}' which does not match the provider's base URL '{expected}'. "
            "The endpoint must be the server-configured value."
        )
