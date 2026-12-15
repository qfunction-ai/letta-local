"""Local-first provider posture (v0.16.43 item 1).

LettaLocal runs local models by default. Local model servers (Ollama, vLLM, LM Studio, ...) are always on, and so
is a generic OpenAI-compatible endpoint: provider type `openai` with a base URL that isn't OpenAI's own host (an
enterprise gateway, a local server). Named cloud providers stay in the code but are off unless the operator
lists their provider types in LETTA_CLOUD_PROVIDERS, e.g. "anthropic,openai" (`openai` there means OpenAI's
own host). Types not on the local list count as cloud, so a new upstream type is off by default.

The setting is read from the server environment only; no API changes it. It governs LettaLocal's provider
integrations. It is not an egress control: a generic endpoint can point anywhere the URL policy allows.

Kept free of heavy imports: llm_client_base and the provider schemas import it.
"""

import ipaddress
import os
from urllib.parse import urlsplit

ENV_VAR = "LETTA_CLOUD_PROVIDERS"

# Provider and endpoint types of local model servers: always on.
LOCAL_TYPES = frozenset(
    {
        "ollama",
        "vllm",
        "sglang",
        "lmstudio",
        "lmstudio_openai",
        "lmstudio-legacy",
        "lmstudio-chatcompletions",
        "localai",
        "llamacpp",
        "llamafile",
        "mlx",
        "bitnet",
        "koboldcpp",
        "webui",
        "webui-legacy",
        "openai_compatible",
    }
)

# Hosts that make provider type `openai` the OpenAI cloud rather than a generic endpoint.
OPENAI_HOSTS = frozenset({"api.openai.com"})


def normalize_cloud_host(value: str) -> str:
    """The ONE host normalizer for provider host comparisons and provider
    base URLs: UTS-46 via the idna package (already in the lock), a single
    trailing dot stripped, lowercase ASCII out. Userinfo (user:pass@host)
    is refused — a URL with credentials is not a host comparison input.

    Raises ValueError on an empty value, userinfo, or a malformed
    (non-IDNA) host. Imported by letta.schemas.providers for its base_url
    validation, so keep this module free of heavy imports.
    """
    if not value:
        raise ValueError("empty provider host")
    if "://" in value:
        parts = urlsplit(value)
        if parts.username or parts.password:
            raise ValueError("userinfo is not allowed in provider URLs")
        host = parts.hostname or ""
    elif "/" in value or ":" in value:
        # schemeless input ("my_vllm:8000/v1", "gw.example:8080"): parse the
        # head as a netloc so a port is never mistaken for the host
        if "@" in value.split("/", 1)[0]:
            raise ValueError("userinfo is not allowed in provider hosts")
        parts = urlsplit("//" + value.split("/", 1)[0])
        host = parts.hostname or ""
    else:
        if "@" in value:
            raise ValueError("userinfo is not allowed in provider hosts")
        host = value
    if host.endswith("."):
        host = host[:-1]
    if not host:
        raise ValueError("empty provider host")
    # IP literals (v4, or v6 unbracketed by urlsplit) never go near IDNA
    try:
        return str(ipaddress.ip_address(host)).lower()
    except ValueError:
        pass
    try:
        host.encode("ascii")
    except UnicodeEncodeError:
        # only a non-ASCII host needs UTS-46; a failure there is refused
        import idna

        try:
            host = idna.encode(host, uts46=True, transitional=False).decode("ascii")
        except idna.IDNAError as e:
            raise ValueError(f"invalid provider host: {e}") from e
    return host.lower()


# The comparison set in its normalized form, so the lookup and the input
# always run through the same UTS-46 / trailing-dot rules.
_OPENAI_HOSTS_NORMALIZED = frozenset(normalize_cloud_host(host) for host in OPENAI_HOSTS)

# Names LETTA_CLOUD_PROVIDERS accepts.
KNOWN_CLOUD = frozenset(
    {
        "anthropic",
        "azure",
        "baseten",
        "bedrock",
        "cerebras",
        "chatgpt_oauth",
        "deepseek",
        "fireworks",
        "google_ai",
        "google_vertex",
        "groq",
        "hugging-face",
        "letta",
        "minimax",
        "mistral",
        "openai",
        "openrouter",
        "pinecone",
        "together",
        "xai",
        "zai",
        "zai_coding",
    }
)


class ProviderDisabled(ValueError):
    """The request would use a cloud provider the operator hasn't turned on."""


def _type_name(provider_type):
    return str(getattr(provider_type, "value", provider_type) or "").strip().lower()


def enabled_cloud_providers(env=None):
    """(the cloud provider types the operator turned on, unknown names in the setting)."""
    env = os.environ if env is None else env
    names = [n.strip().lower() for n in str(env.get(ENV_VAR, "") or "").split(",") if n.strip()]
    known = frozenset(n for n in names if n in KNOWN_CLOUD)
    unknown = [n for n in names if n not in KNOWN_CLOUD]
    return known, unknown


def _openai_url(url):
    if url:
        return url
    try:
        from letta.llm_api.key_binding import server_base_url

        return server_base_url("openai")
    except Exception:
        return "https://api.openai.com/v1"


def cloud_name(provider_type, base_url=None):
    """The LETTA_CLOUD_PROVIDERS name that governs this provider, or None when it is local or a generic endpoint."""
    t = _type_name(provider_type)
    if t in LOCAL_TYPES:
        return None
    if t == "openai":
        host = normalize_cloud_host(_openai_url(base_url))
        return "openai" if host in _OPENAI_HOSTS_NORMALIZED else None
    return t or "unknown"


def provider_allowed(provider_type, base_url=None, env=None) -> bool:
    name = cloud_name(provider_type, base_url)
    return name is None or name in enabled_cloud_providers(env)[0]


def check_allowed(provider_type, base_url=None, env=None) -> None:
    name = cloud_name(provider_type, base_url)
    if name is not None and name not in enabled_cloud_providers(env)[0]:
        raise ProviderDisabled(
            f"The cloud provider '{name}' is off on this server: LettaLocal uses local models by default. "
            f"The operator can turn it on by adding '{name}' to {ENV_VAR}."
        )


def check_config(config, env=None) -> None:
    """Refuse an LLMConfig or EmbeddingConfig whose provider is off."""
    if config is None:
        return
    if hasattr(config, "model_endpoint_type"):
        check_allowed(config.model_endpoint_type, getattr(config, "model_endpoint", None), env)
    elif hasattr(config, "embedding_endpoint_type"):
        check_allowed(config.embedding_endpoint_type, getattr(config, "embedding_endpoint", None), env)


def filter_providers(providers, env=None):
    """Split environment-configured providers into (on, configured but off)."""
    on, off = [], []
    for p in providers:
        (on if provider_allowed(p.provider_type, getattr(p, "base_url", None), env) else off).append(p)
    return on, off


def startup_line(on, off, env=None) -> str:
    """The startup log line. Names only: no URLs, so no credentials."""
    env = os.environ if env is None else env
    enabled, unknown = enabled_cloud_providers(env)

    def label(p):
        if _type_name(p.provider_type) == "openai" and cloud_name(p.provider_type, getattr(p, "base_url", None)) is None:
            return f"{p.name} (generic endpoint)"
        return p.name

    local_on = [label(p) for p in on if cloud_name(p.provider_type, getattr(p, "base_url", None)) is None]
    cloud_on = [p.name for p in on if cloud_name(p.provider_type, getattr(p, "base_url", None)) is not None]
    line = f"Model providers: on: {', '.join(local_on) or 'none'}. "
    if cloud_on:
        line += f"Cloud providers: on: {', '.join(cloud_on)} ({ENV_VAR})"
    elif enabled:
        line += f"Cloud providers: allowed by {ENV_VAR}: {', '.join(sorted(enabled))}; none configured"
    else:
        line += f"Cloud providers: off ({ENV_VAR} unset)"
    if off:
        line += f"; configured but off: {', '.join(p.name for p in off)}"
    if unknown:
        line += f"; unknown names ignored: {', '.join(unknown)}"
    return line + "."


# --- gates on the classes that talk to providers ---

import functools
import inspect

_CONFIG_PARAMS = ("llm_config", "embedding_config")


def _configs_from_call(sig, args, kwargs):
    try:
        bound = sig.bind_partial(*args, **kwargs)
    except TypeError:
        return []
    out = [bound.arguments[n] for n in _CONFIG_PARAMS if n in bound.arguments]
    mapping = bound.arguments.get("agent_llm_config_mapping")
    if isinstance(mapping, dict):
        out.extend(mapping.values())
    return out


def gate_client_method(fn):
    """Wrap an LLM client request method: refuse an off provider before anything is sent."""
    if getattr(fn, "_posture_gated", False):
        return fn
    sig = inspect.signature(fn)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            for c in _configs_from_call(sig, args, kwargs):
                check_config(c)
            return await fn(*args, **kwargs)

    elif inspect.isasyncgenfunction(fn):

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            for c in _configs_from_call(sig, args, kwargs):
                check_config(c)
            async for item in fn(*args, **kwargs):
                yield item

    else:

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for c in _configs_from_call(sig, args, kwargs):
                check_config(c)
            return fn(*args, **kwargs)

    wrapper._posture_gated = True
    return wrapper


def gate_provider_method(fn):
    """Wrap a Provider method that calls the provider: refuse when the provider is off."""
    if getattr(fn, "_posture_gated", False):
        return fn

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def wrapper(self, *args, **kwargs):
            check_allowed(self.provider_type, getattr(self, "base_url", None))
            return await fn(self, *args, **kwargs)

    else:

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            check_allowed(self.provider_type, getattr(self, "base_url", None))
            return fn(self, *args, **kwargs)

    wrapper._posture_gated = True
    return wrapper


CLIENT_GATED = ("request", "request_async", "stream_async", "request_embeddings", "send_llm_batch_request_async")
PROVIDER_GATED = (
    "check_api_key",
    "list_llm_models",
    "list_llm_models_async",
    "list_embedding_models",
    "list_embedding_models_async",
)


def gate_class(cls, names, gate):
    """Gate each named method the class has, its own or inherited (the gates skip one already gated)."""
    for name in names:
        fn = getattr(cls, name, None)
        if callable(fn) and not getattr(fn, "_posture_gated", False):
            setattr(cls, name, gate(fn))
