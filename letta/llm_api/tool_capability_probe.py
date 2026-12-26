"""Whether a model can make native tool calls, or needs the tools in its prompt.

The operator can say it (`tool_calling_mode`). Otherwise the model server is asked:
  - Ollama: its list of capabilities (/api/show), which costs nothing
  - any other: a small request with one tool, to see whether a call comes back

The answer can be yes, no, or "couldn't tell". Only yes and no are kept. A server that
is still loading says nothing about the model, so it must not decide anything for long.
"""

import asyncio
import hashlib
import time
from typing import Optional

import httpx
import openai

from letta.llm_api import vllm_fields
from letta.llm_api.open_requests import Stoppable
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
_now = time.monotonic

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


# What a server says when it can't do tools for this model. The word "tool" alone isn't enough.
_NO_TOOLS_TEXTS = (
    "does not support tools",  # Ollama
    "tool choice requires --enable-auto-tool-choice",  # vLLM without a parser
)


def _optional_fields(llm_config: LLMConfig) -> dict:
    """The fields about thinking, as in every request for this model."""
    if llm_config.model_endpoint_type == "vllm":
        return vllm_fields.the_fields_for(llm_config)
    return {"chat_template_args": {"enable_thinking": True}} if llm_config.enable_reasoner else {}


class CouldNotTell(Exception):
    """The answer says nothing about the model: another status, or an answer that isn't complete."""

    def __init__(self, status_code: int, code: Optional[str] = None):
        super().__init__()
        self.status_code, self.code = status_code, code  # for describe_error


class ToolCapabilityCache:
    """The last clear answer for each address and model, and the checks that are running.

    A check is a task of its own: many turns wait for the same one, and it goes on when a
    turn that waits for it is stopped. A clear answer counts for the address and the
    model. A check and its pause also belong to the key, so that a 401 of one app doesn't
    keep the operator's check from happening.
    """

    CHECK_SECONDS = 30  # for the whole check, so that a server that drips can't hold a turn
    FRESH_SECONDS = 600  # an older answer is still used, while a new check runs
    PAUSE_SECONDS = 60
    AUTH_PAUSE_SECONDS = 300
    MAX_ENTRIES = 256

    _instance: Optional["ToolCapabilityCache"] = None

    def __init__(self) -> None:
        self._answers: dict[tuple, tuple[bool, float]] = {}  # -> native, and when
        self._checks: dict[tuple, asyncio.Task] = {}
        self._pauses: dict[tuple, float] = {}  # -> until when

    @classmethod
    def instance(cls) -> "ToolCapabilityCache":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (for testing)."""
        cls._instance = None

    @staticmethod
    def _model_key(llm_config: LLMConfig) -> tuple:
        return (llm_config.model_endpoint, llm_config.model)

    def get_cached(self, llm_config: LLMConfig) -> Optional[bool]:
        """The last clear answer, or None."""
        return self._answers.get(self._model_key(llm_config), (None, 0))[0]

    def set_cached(self, llm_config: LLMConfig, supports_native: bool) -> None:
        self._keep(self._answers, self._model_key(llm_config), (supports_native, _now()))

    def _keep(self, the_entries: dict, the_key: tuple, the_value) -> None:
        the_entries.pop(the_key, None)
        the_entries[the_key] = the_value
        while len(the_entries) > self.MAX_ENTRIES:  # the oldest goes first
            the_entries.pop(next(iter(the_entries)))

    async def supports_native(self, llm_config: LLMConfig) -> bool:
        """Waits only if there has never been a clear answer. "Couldn't tell" is a no for this turn."""
        the_answer, the_time = self._answers.get(self._model_key(llm_config), (None, 0))
        if the_answer is not None and _now() - the_time < self.FRESH_SECONDS:
            return the_answer
        the_check = self._the_check(llm_config)
        if the_answer is None and the_check is not None:
            # wait() neither stops the check when this turn is stopped, nor raises what the check raises
            this_turn = Stoppable()
            try:
                await this_turn.wait_for(asyncio.wait({the_check}, timeout=self.CHECK_SECONDS))
            finally:
                this_turn.close()
        return bool(self.get_cached(llm_config))

    def _the_check(self, llm_config: LLMConfig) -> Optional[asyncio.Task]:
        """The running check, or a new one. None during a pause."""
        headers = self._probe_auth_header(llm_config)
        # a fingerprint: the key itself is never kept
        the_key = (*self._model_key(llm_config), hashlib.sha256(headers.get("Authorization", "").encode()).hexdigest()[:16])
        the_check = self._checks.get(the_key)
        if the_check is not None and the_check.get_loop() is asyncio.get_running_loop():
            return the_check
        if self._pauses.get(the_key, 0) > _now():
            return None
        # a copy, because the turn goes on changing its own
        the_check = asyncio.create_task(self._check(llm_config.model_copy(), headers, the_key))
        self._checks[the_key] = the_check  # this also keeps Python from throwing the task away
        the_check.add_done_callback(lambda _: self._checks.pop(the_key, None))
        return the_check

    async def _check(self, llm_config: LLMConfig, headers: dict, the_key: tuple) -> None:
        the_model = f"{llm_config.model} at {_display_url_or(llm_config.model_endpoint or '')}"
        try:
            # httpx only limits the time between two pieces
            async with asyncio.timeout(self.CHECK_SECONDS), httpx.AsyncClient(timeout=self.CHECK_SECONDS, follow_redirects=False) as client:
                if llm_config.model_endpoint_type == "ollama":
                    supports_native = await self._ask_ollama(client, llm_config)
                else:
                    supports_native = await self._ask_with_a_tool(client, llm_config, headers)
        except Exception as e:
            pause_duration = self.AUTH_PAUSE_SECONDS if getattr(e, "status_code", None) in (401, 403) else self.PAUSE_SECONDS
            self._keep(self._pauses, the_key, _now() + pause_duration)
            logger.warning(
                f"Couldn't tell whether {the_model} makes native tool calls ({describe_error(e)}). Until there is an "
                f"answer, the tools go into its prompt. Next check in {pause_duration} seconds at the earliest."
            )
            return
        self.set_cached(llm_config, supports_native)
        mode = "native" if supports_native else "prompt"
        logger.info(f"Checked the tool calls of {the_model}: {mode}")

    async def _ask_ollama(self, client: httpx.AsyncClient, llm_config: LLMConfig) -> bool:
        the_address = (llm_config.model_endpoint or "").rstrip("/").removesuffix("/v1")
        response = await client.post(f"{the_address}/api/show", json={"name": llm_config.model, "verbose": False})
        if response.status_code != 200:
            raise CouldNotTell(response.status_code)
        capabilities = response.json().get("capabilities")
        if not isinstance(capabilities, list):
            raise CouldNotTell(response.status_code, "no_list_of_capabilities")
        return "tools" in capabilities

    async def _ask_with_a_tool(self, client: httpx.AsyncClient, llm_config: LLMConfig, headers: dict) -> bool:
        # A no needs two answers: some models (Gemma) don't answer the same way each time
        for _ in range(2):
            response = await self._one_answer(client, llm_config, headers)
            if response.status_code == 400 and any(a_text in response.text for a_text in _NO_TOOLS_TEXTS):
                return False
            if response.status_code != 200:
                raise CouldNotTell(response.status_code)
            choice = response.json()["choices"][0]
            if choice["message"].get("tool_calls"):
                return True
            if choice.get("finish_reason") != "stop":
                raise CouldNotTell(response.status_code, choice.get("finish_reason"))
        return False

    async def _one_answer(self, client: httpx.AsyncClient, llm_config: LLMConfig, headers: dict) -> httpx.Response:
        """One request, and again without a field that the server refuses, as for a turn."""
        payload = {
            "model": llm_config.model,
            "messages": [{"role": "user", "content": "Call the echo tool with text 'test'."}],
            "tools": [_PROBE_TOOL],
            "max_tokens": 500,  # room to think before the call
            "stream": False,
        }
        attempt = vllm_fields.Attempt({"extra_body": _optional_fields(llm_config)}, llm_config)
        while True:
            response = await client.post(
                f"{(llm_config.model_endpoint or '').rstrip('/')}/chat/completions",
                json={**payload, **attempt.request_data["extra_body"]},
                headers=headers,
            )
            if response.status_code != 400:
                if response.status_code == 200:
                    attempt.remember_what_was_refused()
                return response
            try:
                attempt.leave_out_the_refused_field_or_raise(openai.BadRequestError(response.text, response=response, body=None))
            except openai.BadRequestError:
                return response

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


def _the_known_mode(llm_config: LLMConfig) -> Optional[str]:
    """What the operator said, or what this turn has found out already."""
    if llm_config.tool_calling_mode is not None:
        return llm_config.tool_calling_mode
    if llm_config.resolved_tool_calling_mode is not None:
        return llm_config.resolved_tool_calling_mode
    the_mode = llm_config.constraints.tool_calling_mode if llm_config.constraints is not None else "auto"
    return None if the_mode == "auto" else the_mode


def resolve_tool_calling_mode(llm_config: LLMConfig) -> str:
    """The mode of a request: "native" or "prompt". It only reads, and never asks the server.

    Whoever builds a request goes through LLMClientBase.prepare_request_data, which awaits
    resolve_tool_calling_mode_async first.
    """
    the_mode = _the_known_mode(llm_config)
    if the_mode is None:
        logger.error(f"Nobody checked the tool calls of {llm_config.model} before this request. The tools go into its prompt.")
        return "prompt"
    llm_config.resolved_tool_calling_mode = the_mode
    return the_mode


async def resolve_tool_calling_mode_async(llm_config: LLMConfig) -> str:
    """The mode of a turn: "native" or "prompt". Asks the model server if nobody has said it.

    The turn keeps it (`llm_config.resolved_tool_calling_mode`), also if the answer changes meanwhile.
    """
    the_mode = _the_known_mode(llm_config)
    if the_mode is None:
        the_mode = "native" if await ToolCapabilityCache.instance().supports_native(llm_config) else "prompt"
        if llm_config.constraints is not None:
            llm_config.constraints.relax_constraints_after_probe(the_mode)
    llm_config.resolved_tool_calling_mode = the_mode
    return the_mode
