"""Runtime capability probe for local model tool-calling support.

When tool_calling_mode="auto" (the default for local providers), this module
detects whether the model supports native OpenAI-style tool calling. The result
is cached in-memory so the probe only runs once per (endpoint, model) pair per
process lifetime.

Probe strategies:
  - Ollama: Query /api/show for the model's capabilities array. If "tools"
    is present, the model supports native tool calling. Zero inference cost.
  - Generic (vLLM, SGLang, LocalAI, etc.): Send a minimal test request with
    one tool definition. If the response contains a native tool_calls field,
    the model supports it. Otherwise, fall back to prompt-based tool calling.

Both sync and async probe methods are provided. The async versions use httpx
and should be preferred in the agent loop.
"""

import hashlib
import threading
import time
from typing import Optional

import httpx
import requests

from letta.llm_api import vllm_fields
from letta.llm_api.key_binding import PLACEHOLDER_KEY, KeyBindingRefused, resolve_api_key
from letta.log import describe_error, get_logger
from letta.schemas.enums import ProviderCategory
from letta.schemas.llm_config import LLMConfig


def _display_url_or(url: str) -> str:
    """The endpoint for log lines: scheme://host:port/path via the key
    binder's display rule (never userinfo, query, or any key material)."""
    from letta.llm_api.key_binding import _display_url

    return _display_url(url)


logger = get_logger(__name__)

# Minimal tool definition for the generic probe
_PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "echo",
        "description": "Echo the input text back.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text to echo back.",
                }
            },
            "required": ["text"],
        },
    },
}


# The probe's own address: a refusal it learns is the probe's, and the
# agent's request keeps its field.
_THE_PROBE_ADDRESS = "the-capability-probe"


def _apply_thinking_flags(llm_config, payload: dict) -> None:
    """Thinking flags for capability probes: Ollama-style chat_template_args for
    enable_reasoner models; vLLM (by model_endpoint_type) reads chat_template_kwargs
    and must receive enable_thinking in BOTH directions (Qwen3 thinks by default).

    The optional fields are built by the one function that holds them, so
    that nobody else writes one of them.
    """
    if llm_config.enable_reasoner:
        payload["chat_template_args"] = {"enable_thinking": True}
    if llm_config.model_endpoint_type == "vllm":
        payload.pop("chat_template_args", None)  # vLLM ignores this key; send only kwargs
        payload.pop("chat_template_kwargs", None)
        payload.pop("reasoning_effort", None)
        # The probe's request is not the agent's request: its own
        # address tells the memory the two apart, so a refusal the
        # probe learns is not the agent's.
        the_optional = vllm_fields.the_fields_for(
            the_model=llm_config.model,
            enable_reasoner=llm_config.enable_reasoner,
            thinking_level=getattr(llm_config, "thinking_level", None),
            the_endpoint_type=llm_config.model_endpoint_type,
            the_address=_THE_PROBE_ADDRESS,
        )
        payload.update(the_optional.the_fields())


class ToolCapabilityCache:
    """Thread-safe in-memory cache for tool-calling capability detection.

    Key format: "{model_endpoint}::{model}"
    Value: True = native tool calling supported, False = prompt mode needed
    """

    _instance: Optional["ToolCapabilityCache"] = None
    _lock = threading.Lock()

    # A 401/403 probe is "couldn't tell": remember that for TTL seconds so
    # an endpoint behind a key costs ONE unauthenticated POST + WARNING per
    # window instead of one per request (only vllm gets a key, so openai/
    # sglang/lmstudio/openai_compatible endpoints behind a key hit this).
    _AUTH_UNAVAILABLE_TTL_SEC = 300

    def __init__(self) -> None:
        self._cache: dict[str, bool] = {}
        self._probing: set[str] = set()  # prevent concurrent probes for same key
        self._auth_unavailable_until: dict[str, float] = {}

    @classmethod
    def instance(cls) -> "ToolCapabilityCache":
        """Get the singleton cache instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (for testing)."""
        with cls._lock:
            cls._instance = None

    def _auth_window_active(self, key: str) -> bool:
        """True iff the key's auth-unavailable deadline is still ahead of
        now. A True/False probe result clears the deadline."""
        deadline = self._auth_unavailable_until.get(key)
        if deadline is None:
            return False
        if time.monotonic() >= deadline:
            self._auth_unavailable_until.pop(key, None)
            return False
        return True

    def _cache_key(self, llm_config: LLMConfig) -> str:
        return f"{llm_config.model_endpoint}::{llm_config.model}"

    def _credential_fingerprint(self, headers: dict) -> str:
        """A short fingerprint of the credential the probe actually
        sends: sha256(api_key)[:16], or 'nokey' when no Authorization
        header is sent. The key itself is never stored or logged."""
        auth = headers.get("Authorization")
        if not auth:
            return "nokey"
        # the header is 'Bearer <key>'
        secret = auth.split(" ", 1)[1] if " " in auth else auth
        return hashlib.sha256(secret.encode()).hexdigest()[:16]

    def _auth_window_key(self, llm_config: LLMConfig, headers: dict) -> str:
        """The auth-refused window is per CREDENTIAL, not per endpoint:
        'endpoint::model|<fingerprint>'. A keyless 401 must not suppress
        the keyed probe of the same endpoint+model (and vice versa)."""
        return f"{self._cache_key(llm_config)}|{self._credential_fingerprint(headers)}"

    def get_cached(self, llm_config: LLMConfig) -> Optional[bool]:
        """Return cached capability, or None if not yet probed."""
        return self._cache.get(self._cache_key(llm_config))

    def set_cached(self, llm_config: LLMConfig, supports_native: bool) -> None:
        """Manually set the cached capability (for testing or pre-seeding)."""
        self._cache[self._cache_key(llm_config)] = supports_native

    def probe(self, llm_config: LLMConfig) -> bool:
        """Probe whether the model supports native tool calling.

        Returns True if native tool calling is supported, False if prompt-based
        tool calling should be used. Results are cached after the first probe.
        An auth-refused (401/403) probe is remembered for
        _AUTH_UNAVAILABLE_TTL_SEC: inside that window False is returned
        with no request and no log.
        """
        key = self._cache_key(llm_config)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        headers = self._probe_auth_header(llm_config)
        window_key = self._auth_window_key(llm_config, headers)
        if self._auth_window_active(window_key):
            # auth refused recently FOR THIS CREDENTIAL: no request, no
            # log, prompt mode
            return False

        # Prevent concurrent probes for the same key
        with self._lock:
            if key in self._probing:
                # Another thread is probing — assume prompt mode for safety
                return False
            self._probing.add(key)

        try:
            result = self._do_probe(llm_config, headers=headers)
            if result == self._AUTH_UNAVAILABLE:
                # auth refused the probe: "couldn't tell" — prompt mode
                # for this call, NOT cached as a capability, but the
                # refusal IS remembered for the TTL window per credential
                # (one request + one WARNING per window instead of per
                # request)
                self._auth_unavailable_until[window_key] = time.monotonic() + self._AUTH_UNAVAILABLE_TTL_SEC
                return False
            self._auth_unavailable_until.pop(window_key, None)
            self._cache[key] = result
            return result
        finally:
            with self._lock:
                self._probing.discard(key)

    def _probe_auth_header(self, llm_config: LLMConfig) -> dict:
        """The Authorization header for the probe request, or {} for none.

        The probe authenticates ONLY a vLLM-typed endpoint (the same
        binding as OpenAIClient._key_provider: the server's vllm_api_key
        goes to the operator's vllm_api_base), so a vLLM behind a key is
        probed WITH the key. Every other provider — including openai,
        whose cloud-off posture means the server key must not leak onto
        probe traffic — gets NO header, and resolve_api_key is not even
        called. When the binding refuses (a URL the server didn't
        configure), no Authorization header is sent — never send a key to
        an unapproved URL. BYOK configs have no actor here, so a BYOK vLLM
        is probed unauthenticated (the key can't be resolved)."""
        if (llm_config.model_endpoint_type or "").lower() != "vllm":
            return {}
        try:
            api_key = resolve_api_key(
                "vllm",
                llm_config.model_endpoint,
                byok=llm_config.provider_category == ProviderCategory.byok,
            )
        except KeyBindingRefused:
            return {}
        if not api_key or api_key == PLACEHOLDER_KEY:
            return {}
        return {"Authorization": f"Bearer {api_key}"}

    # _do_probe/_do_probe_async return this to mean "auth refused the
    # request (401/403)": the probe cannot tell whether the model
    # supports tools, so probe() returns prompt mode for this call but
    # must NOT cache the result (a cached False would stick for the
    # process lifetime; a key fix or retry would never be retried).
    _AUTH_UNAVAILABLE = "auth-unavailable"

    def _do_probe(self, llm_config: LLMConfig, headers: dict | None = None) -> bool:
        """Perform the actual probe based on provider type."""
        endpoint_type = (llm_config.model_endpoint_type or "").lower()

        # Ollama: use /api/show to check capabilities (zero inference cost)
        if endpoint_type == "ollama":
            return self._probe_ollama(llm_config)

        # Generic: send a test request with a tool
        return self._probe_generic(llm_config, headers=headers)

    def _probe_ollama(self, llm_config: LLMConfig) -> bool:
        """Query Ollama's /api/show endpoint for model capabilities.

        Ollama (since PR #10066) returns a `capabilities` array. If "tools"
        is in the array, the model supports native tool calling.
        """
        # Derive the native Ollama API URL from the OpenAI-compatible endpoint
        # e.g. http://localhost:11434/v1 -> http://localhost:11434
        base_url = llm_config.model_endpoint or ""
        if base_url.endswith("/v1") or base_url.endswith("/v1/"):
            ollama_api_url = base_url.rstrip("/").removesuffix("/v1")
        else:
            ollama_api_url = base_url.rstrip("/")

        show_url = f"{ollama_api_url}/api/show"
        payload = {"name": llm_config.model, "verbose": False}

        try:
            resp = requests.post(show_url, json=payload, timeout=10, allow_redirects=False)
            if resp.status_code != 200:
                logger.warning(
                    f"Ollama capability probe failed for {llm_config.model}: "
                    f"HTTP {resp.status_code}"
                )
                return False

            data = resp.json()
            capabilities = data.get("capabilities", [])

            if "tools" in capabilities:
                logger.info(
                    f"Ollama model {llm_config.model} supports native tool calling "
                    f"(capabilities: {capabilities})"
                )
                return True
            else:
                logger.info(
                    f"Ollama model {llm_config.model} does NOT support native tool calling "
                    f"(capabilities: {capabilities})"
                )
                return False

        except requests.RequestException as e:
            logger.warning(
                f"Ollama capability probe error for {llm_config.model}: {describe_error(e)}"
            )
            return False

    def _probe_generic(self, llm_config: LLMConfig, headers: dict | None = None) -> bool:
        """Send a minimal test request with one tool to check native support.

        If the response contains a tool_calls field with at least one entry,
        the model supports native tool calling. If the response is text-only
        or returns an error about tools, it doesn't.

        Some models are non-deterministic — they may produce native tool calls
        on some requests but not others (e.g., Gemma 4 on vLLM). We run the
        probe up to 2 times. If ANY attempt produces a native tool call, we
        report True. The agent loop's retry mechanism handles occasional
        failures.
        """
        # Try up to 2 times — models like Gemma 4 on vLLM are non-deterministic
        any_success = False
        for attempt in range(2):
            result = self._probe_generic_once(llm_config, attempt=attempt, headers=headers)
            if result == self._AUTH_UNAVAILABLE:
                # auth refused: retrying cannot help — stop with "no
                # success" and let probe() skip the cache
                return result
            if result:
                any_success = True
                break
            # If the first attempt failed, try once more — the model
            # might be non-deterministic about tool calling format.

        if not any_success:
            logger.info(
                f"Model {llm_config.model} does NOT support native tool calling "
                f"(both probe attempts returned no tool calls)"
            )
        return any_success

    def _probe_generic_once(self, llm_config: LLMConfig, attempt: int = 0, headers: dict | None = None) -> bool:
        """Single attempt at the generic probe."""
        endpoint = llm_config.model_endpoint or ""
        url = f"{endpoint.rstrip('/')}/chat/completions"

        payload = {
            "model": llm_config.model,
            "messages": [
                {"role": "user", "content": "Call the echo tool with text 'test'."}
            ],
            "tools": [_PROBE_TOOL],
            "max_tokens": 50,
            "stream": False,
        }

        # Enable thinking mode for reasoning models (e.g., Ollama gemma4)
        # Without this, reasoning models produce text instead of tool calls.
        # Also increase max_tokens — reasoning models need thinking tokens before
        # the tool call, and 50 is too low for that.
        _apply_thinking_flags(llm_config, payload)
        if llm_config.enable_reasoner:
            payload["max_tokens"] = 500

        merged_headers = {"Content-Type": "application/json"}
        merged_headers.update(headers if headers is not None else self._probe_auth_header(llm_config))
        headers = merged_headers

        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=30, allow_redirects=False)

            # If the provider returns 400 with "does not support tools", it's clear
            if resp.status_code == 400:
                error_msg = resp.text.lower()
                if "does not support tools" in error_msg or "tool" in error_msg:
                    logger.info(
                        f"Provider {_display_url_or(endpoint)} rejected tools for {llm_config.model}: "
                        f"falling back to prompt-based tool calling"
                    )
                    return False

            if resp.status_code in (401, 403):
                # auth refused the PROBE, not the model's capability:
                # "couldn't tell" — probe() remembers this for the TTL
                # window, so this warning appears once per window
                logger.warning(
                    f"Capability probe could not authenticate to "
                    f"{_display_url_or(endpoint)} (HTTP {resp.status_code}); "
                    f"treating as prompt-based tool calling; next probe in "
                    f"{self._AUTH_UNAVAILABLE_TTL_SEC}s"
                )
                return self._AUTH_UNAVAILABLE

            if resp.status_code != 200:
                logger.warning(
                    f"Generic capability probe failed for {llm_config.model}: "
                    f"HTTP {resp.status_code}"
                )
                return False

            data = resp.json()
            choices = data.get("choices", [])
            if not choices:
                return False

            message = choices[0].get("message", {})
            tool_calls = message.get("tool_calls", [])

            if tool_calls:
                logger.info(
                    f"Model {llm_config.model} supports native tool calling "
                    f"(probe attempt {attempt+1} returned {len(tool_calls)} tool call(s))"
                )
                return True
            else:
                logger.info(
                    f"Model {llm_config.model} probe attempt {attempt+1}: "
                    f"no native tool calls in response"
                )
                return False

        except requests.RequestException as e:
            logger.warning(
                f"Generic capability probe error for {llm_config.model}: {describe_error(e)}"
            )
            return False

    # -------------------------------------------------------
    # Async probe methods (use httpx, non-blocking)
    # -------------------------------------------------------

    async def probe_async(self, llm_config: LLMConfig) -> bool:
        """Async version of probe(). Uses httpx instead of requests.

        Returns True if native tool calling is supported, False if prompt-based
        tool calling should be used. Results are cached after the first probe.
        An auth-refused (401/403) probe is remembered for
        _AUTH_UNAVAILABLE_TTL_SEC — identical to the sync path.
        """
        key = self._cache_key(llm_config)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        headers = self._probe_auth_header(llm_config)
        window_key = self._auth_window_key(llm_config, headers)
        if self._auth_window_active(window_key):
            # auth refused recently FOR THIS CREDENTIAL: no request, no
            # log, prompt mode
            return False

        with self._lock:
            if key in self._probing:
                return False
            self._probing.add(key)

        try:
            result = await self._do_probe_async(llm_config, headers=headers)
            if result == self._AUTH_UNAVAILABLE:
                # auth refused the probe: "couldn't tell" — prompt mode
                # for this call, remembered for the TTL window per
                # credential (identical to the sync path)
                self._auth_unavailable_until[window_key] = time.monotonic() + self._AUTH_UNAVAILABLE_TTL_SEC
                return False
            self._auth_unavailable_until.pop(window_key, None)
            self._cache[key] = result
            return result
        finally:
            with self._lock:
                self._probing.discard(key)

    async def _do_probe_async(self, llm_config: LLMConfig, headers: dict | None = None) -> bool:
        """Perform the actual async probe based on provider type."""
        endpoint_type = (llm_config.model_endpoint_type or "").lower()

        if endpoint_type == "ollama":
            return await self._probe_ollama_async(llm_config)

        return await self._probe_generic_async(llm_config, headers=headers)

    async def _probe_ollama_async(self, llm_config: LLMConfig) -> bool:
        """Async version of _probe_ollama using httpx."""
        base_url = llm_config.model_endpoint or ""
        if base_url.endswith("/v1") or base_url.endswith("/v1/"):
            ollama_api_url = base_url.rstrip("/").removesuffix("/v1")
        else:
            ollama_api_url = base_url.rstrip("/")

        show_url = f"{ollama_api_url}/api/show"
        payload = {"name": llm_config.model, "verbose": False}

        try:
            async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as client:
                resp = await client.post(show_url, json=payload)

            if resp.status_code != 200:
                logger.warning(
                    f"Ollama capability probe failed for {llm_config.model}: "
                    f"HTTP {resp.status_code}"
                )
                return False

            data = resp.json()
            capabilities = data.get("capabilities", [])

            if "tools" in capabilities:
                logger.info(
                    f"Ollama model {llm_config.model} supports native tool calling "
                    f"(capabilities: {capabilities})"
                )
                return True
            else:
                logger.info(
                    f"Ollama model {llm_config.model} does NOT support native tool calling "
                    f"(capabilities: {capabilities})"
                )
                return False

        except (httpx.HTTPError, Exception) as e:
            logger.warning(
                f"Ollama capability probe error for {llm_config.model}: {describe_error(e)}"
            )
            return False

    async def _probe_generic_async(self, llm_config: LLMConfig, headers: dict | None = None) -> bool:
        """Async version of _probe_generic using httpx.

        Tries up to 2 times for non-deterministic models.
        """
        any_success = False
        for attempt in range(2):
            result = await self._probe_generic_once_async(llm_config, attempt=attempt, headers=headers)
            if result == self._AUTH_UNAVAILABLE:
                # auth refused: retrying cannot help
                return result
            if result:
                any_success = True
                break

        if not any_success:
            logger.info(
                f"Model {llm_config.model} does NOT support native tool calling "
                f"(both probe attempts returned no tool calls)"
            )
        return any_success

    async def _probe_generic_once_async(self, llm_config: LLMConfig, attempt: int = 0, headers: dict | None = None) -> bool:
        """Single async attempt at the generic probe."""
        endpoint = llm_config.model_endpoint or ""
        url = f"{endpoint.rstrip('/')}/chat/completions"

        payload = {
            "model": llm_config.model,
            "messages": [
                {"role": "user", "content": "Call the echo tool with text 'test'."}
            ],
            "tools": [_PROBE_TOOL],
            "max_tokens": 50,
            "stream": False,
        }

        # Enable thinking mode for reasoning models (e.g., Ollama gemma4)
        # Without this, reasoning models produce text instead of tool calls.
        # Also increase max_tokens — reasoning models need thinking tokens before
        # the tool call, and 50 is too low for that.
        _apply_thinking_flags(llm_config, payload)
        if llm_config.enable_reasoner:
            payload["max_tokens"] = 500

        merged_headers = {"Content-Type": "application/json"}
        merged_headers.update(headers if headers is not None else self._probe_auth_header(llm_config))
        headers = merged_headers

        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as client:
                resp = await client.post(url, json=payload, headers=headers)

            if resp.status_code == 400:
                error_msg = resp.text.lower()
                if "does not support tools" in error_msg or "tool" in error_msg:
                    logger.info(
                        f"Provider {_display_url_or(endpoint)} rejected tools for {llm_config.model}: "
                        f"falling back to prompt-based tool calling"
                    )
                    return False

            if resp.status_code in (401, 403):
                # auth refused the PROBE, not the model's capability:
                # "couldn't tell" — probe_async() remembers this for the
                # TTL window, so this warning appears once per window
                logger.warning(
                    f"Capability probe could not authenticate to "
                    f"{_display_url_or(endpoint)} (HTTP {resp.status_code}); "
                    f"treating as prompt-based tool calling; next probe in "
                    f"{self._AUTH_UNAVAILABLE_TTL_SEC}s"
                )
                return self._AUTH_UNAVAILABLE

            if resp.status_code != 200:
                logger.warning(
                    f"Generic capability probe failed for {llm_config.model}: "
                    f"HTTP {resp.status_code}"
                )
                return False

            data = resp.json()
            choices = data.get("choices", [])
            if not choices:
                return False

            message = choices[0].get("message", {})
            tool_calls = message.get("tool_calls", [])

            if tool_calls:
                logger.info(
                    f"Model {llm_config.model} supports native tool calling "
                    f"(probe attempt {attempt+1} returned {len(tool_calls)} tool call(s))"
                )
                return True
            else:
                logger.info(
                    f"Model {llm_config.model} probe attempt {attempt+1}: "
                    f"no native tool calls in response"
                )
                return False

        except (httpx.HTTPError, Exception) as e:
            logger.warning(
                f"Generic capability probe error for {llm_config.model}: {describe_error(e)}"
            )
            return False


def resolve_tool_calling_mode(llm_config: LLMConfig) -> str:
    """Resolve tool_calling_mode to "native" or "prompt" (sync).

    Resolution order:
    1. Override — if llm_config.tool_calling_mode is set, use it (user knows best)
    2. Pre-resolved — cached value from a previous call
    3. Constraints — explicit mode from model constraints
    4. Probe — when constraints is None, probe instead of assuming native

    For async callers, use resolve_tool_calling_mode_async() instead.

    Returns:
        "native" or "prompt"
    """
    # 1. Check override first — user knows best
    if llm_config.tool_calling_mode is not None:
        llm_config.resolved_tool_calling_mode = llm_config.tool_calling_mode
        return llm_config.tool_calling_mode

    # 2. Check pre-resolved value
    if llm_config.resolved_tool_calling_mode is not None:
        return llm_config.resolved_tool_calling_mode

    # 3. Check constraints
    if llm_config.constraints is not None:
        mode = llm_config.constraints.tool_calling_mode
        if mode in ("native", "prompt"):
            return mode

        if mode == "auto":
            cache = ToolCapabilityCache.instance()
            supports_native = cache.probe(llm_config)
            resolved = "native" if supports_native else "prompt"
            logger.info(
                f"Resolved tool_calling_mode='auto' to '{resolved}' for "
                f"{llm_config.model} on {llm_config.model_endpoint_type}"
            )
            llm_config.resolved_tool_calling_mode = resolved
            llm_config.constraints.relax_constraints_after_probe(resolved)
            return resolved

        # Unknown mode — default to native
        logger.warning(f"Unknown tool_calling_mode '{mode}', defaulting to 'native'")
        return "native"

    # 4. No constraints — probe instead of assuming native
    cache = ToolCapabilityCache.instance()
    supports_native = cache.probe(llm_config)
    resolved = "native" if supports_native else "prompt"
    logger.info(
        f"No constraints set for {llm_config.model} on {llm_config.model_endpoint_type}, "
        f"probe resolved to '{resolved}'"
    )
    llm_config.resolved_tool_calling_mode = resolved
    return resolved


async def resolve_tool_calling_mode_async(llm_config: LLMConfig) -> str:
    """Resolve tool_calling_mode to "native" or "prompt" (async).

    Preferred over the sync version in async contexts (agent loop, etc.).
    Uses httpx for non-blocking HTTP calls. Stores the resolved mode on
    llm_config.resolved_tool_calling_mode for downstream code to read.

    Resolution order:
    1. Override — if llm_config.tool_calling_mode is set, use it (user knows best)
    2. Pre-resolved — cached value from a previous call
    3. Constraints — explicit mode from model constraints
    4. Probe — when constraints is None, probe instead of assuming native

    Returns:
        "native" or "prompt"
    """
    # 1. Check override first — user knows best
    if llm_config.tool_calling_mode is not None:
        llm_config.resolved_tool_calling_mode = llm_config.tool_calling_mode
        return llm_config.tool_calling_mode

    # 2. Check pre-resolved value
    if llm_config.resolved_tool_calling_mode is not None:
        return llm_config.resolved_tool_calling_mode

    # 3. Check constraints
    if llm_config.constraints is not None:
        mode = llm_config.constraints.tool_calling_mode
        if mode in ("native", "prompt"):
            llm_config.resolved_tool_calling_mode = mode
            return mode

        if mode == "auto":
            cache = ToolCapabilityCache.instance()
            supports_native = await cache.probe_async(llm_config)
            resolved = "native" if supports_native else "prompt"
            logger.info(
                f"Resolved tool_calling_mode='auto' to '{resolved}' for "
                f"{llm_config.model} on {llm_config.model_endpoint_type}"
            )
            llm_config.resolved_tool_calling_mode = resolved
            llm_config.constraints.relax_constraints_after_probe(resolved)
            return resolved

        logger.warning(f"Unknown tool_calling_mode '{mode}', defaulting to 'native'")
        return "native"

    # 4. No constraints — probe instead of assuming native
    cache = ToolCapabilityCache.instance()
    supports_native = await cache.probe_async(llm_config)
    resolved = "native" if supports_native else "prompt"
    logger.info(
        f"No constraints set for {llm_config.model} on {llm_config.model_endpoint_type}, "
        f"probe resolved to '{resolved}'"
    )
    llm_config.resolved_tool_calling_mode = resolved
    return resolved
