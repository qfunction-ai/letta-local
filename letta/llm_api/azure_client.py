import json
from typing import List, Optional, Tuple

from openai import AsyncAzureOpenAI, AsyncOpenAI, AsyncStream, AzureOpenAI, OpenAI
from openai.types.chat.chat_completion import ChatCompletion
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk
from openai.types.responses.response_stream_event import ResponseStreamEvent

from letta.helpers.json_helpers import sanitize_unicode_surrogates
from letta.llm_api.http_clients import provider_async_http_client, provider_sync_http_client
from letta.llm_api.key_binding import KeyBindingRefused, resolve_api_key, server_base_url
from letta.llm_api.openai_client import OpenAIClient
from letta.log import describe_error, get_logger
from letta.otel.tracing import trace_method
from letta.schemas.embedding_config import EmbeddingConfig
from letta.schemas.enums import ProviderCategory
from letta.schemas.llm_config import LLMConfig
from letta.settings import model_settings

logger = get_logger(__name__)

def _request_excerpt(request_data: dict) -> str:
    """A size-bounded excerpt of the provider request for an error log.

    The full request carries the whole prompt, so it is NOT logged. The
    excerpt is recorded only when provider trace capture is on (the same
    switch that governs the trace), and it is bounded either way.
    """
    from letta.otel.tracing import _payload_capture_enabled

    if not _payload_capture_enabled():
        return "<request data withheld: provider trace capture is off>"
    try:
        text = json.dumps(request_data)
    except Exception:
        return "<request data unavailable>"
    return text[:2000]



class AzureClient(OpenAIClient):
    @staticmethod
    def _is_v1_endpoint(base_url: str) -> bool:
        if not base_url:
            return False
        return base_url.rstrip("/").endswith("/openai/v1")

    def get_byok_overrides(self, llm_config: LLMConfig) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        if llm_config.provider_category == ProviderCategory.byok:
            from letta.services.provider_manager import ProviderManager

            return ProviderManager().get_azure_credentials(llm_config.provider_name, actor=self.actor)

        return None, None, None

    async def get_byok_overrides_async(self, llm_config: LLMConfig) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        if llm_config.provider_category == ProviderCategory.byok:
            from letta.services.provider_manager import ProviderManager

            return await ProviderManager().get_azure_credentials_async(llm_config.provider_name, actor=self.actor)

        return None, None, None

    KEY_PROVIDER = "azure"  # inherited OpenAIClient paths bind this provider's key

    def _resolve_credentials(self, llm_config: Optional[LLMConfig], api_key, base_url, api_version):
        """ v0.16.42: a BYOK config uses only its own key AND its own base URL; anything else uses
        only the server's key AND the server's base URL. Never a mix. For v1 endpoints, api_version is
        not required."""
        if llm_config is not None and llm_config.provider_category == ProviderCategory.byok:
            if not api_key:
                raise KeyBindingRefused("BYOK Azure provider has no key; the server key is never substituted.")
            if not base_url:
                raise KeyBindingRefused("BYOK Azure provider has no base URL; the server's is never substituted.")
        else:
            base_url = server_base_url("azure")
            if not base_url:
                raise KeyBindingRefused("No Azure base URL is configured (AZURE_BASE_URL).")
            api_key = resolve_api_key("azure", base_url)
            api_version = None
        if not api_version and not self._is_v1_endpoint(base_url):
            api_version = model_settings.azure_api_version
        return api_key, base_url, api_version

    @trace_method
    def request(self, request_data: dict, llm_config: LLMConfig) -> dict:
        """
        Performs underlying synchronous request to OpenAI API and returns raw response dict.
        """
        api_key, base_url, api_version = self.get_byok_overrides(llm_config)
        api_key, base_url, api_version = self._resolve_credentials(llm_config, api_key, base_url, api_version)

        if self._is_v1_endpoint(base_url):
            client = OpenAI(api_key=api_key, base_url=base_url, http_client=provider_sync_http_client())
        else:
            client = AzureOpenAI(api_key=api_key, azure_endpoint=base_url, api_version=api_version, http_client=provider_sync_http_client())

        # Route based on payload shape: Responses uses 'input', Chat Completions uses 'messages'
        if "input" in request_data and "messages" not in request_data:
            resp = client.responses.create(**request_data)
            return resp.model_dump()
        else:
            response: ChatCompletion = client.chat.completions.create(**request_data)
            return response.model_dump()

    @trace_method
    async def request_async(self, request_data: dict, llm_config: LLMConfig) -> dict:
        """
        Performs underlying asynchronous request to OpenAI API and returns raw response dict.
        """
        request_data = sanitize_unicode_surrogates(request_data)

        api_key, base_url, api_version = await self.get_byok_overrides_async(llm_config)
        api_key, base_url, api_version = self._resolve_credentials(llm_config, api_key, base_url, api_version)

        try:
            if self._is_v1_endpoint(base_url):
                client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=provider_async_http_client())
            else:
                client = AsyncAzureOpenAI(api_key=api_key, azure_endpoint=base_url, api_version=api_version, http_client=provider_async_http_client())

            # Route based on payload shape: Responses uses 'input', Chat Completions uses 'messages'
            if "input" in request_data and "messages" not in request_data:
                resp = await client.responses.create(**request_data)
                return resp.model_dump()
            else:
                response: ChatCompletion = await client.chat.completions.create(**request_data)
                return response.model_dump()
        except Exception as e:
            raise self.handle_llm_error(e, llm_config=llm_config)

    @trace_method
    async def stream_async(self, request_data: dict, llm_config: LLMConfig) -> AsyncStream[ChatCompletionChunk | ResponseStreamEvent]:
        """
        Performs underlying asynchronous streaming request to Azure/OpenAI and returns the async stream iterator.
        """
        request_data = sanitize_unicode_surrogates(request_data)

        api_key, base_url, api_version = await self.get_byok_overrides_async(llm_config)
        api_key, base_url, api_version = self._resolve_credentials(llm_config, api_key, base_url, api_version)

        if self._is_v1_endpoint(base_url):
            client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=provider_async_http_client())
        else:
            client = AsyncAzureOpenAI(api_key=api_key, azure_endpoint=base_url, api_version=api_version, http_client=provider_async_http_client())

        # Route based on payload shape: Responses uses 'input', Chat Completions uses 'messages'
        if "input" in request_data and "messages" not in request_data:
            try:
                response_stream: AsyncStream[ResponseStreamEvent] = await client.responses.create(
                    **request_data,
                    stream=True,
                )
            except Exception as e:
                logger.error(f"Error streaming Azure Responses request: {describe_error(e)} with request data: {_request_excerpt(request_data)}")
                raise e
        else:
            try:
                response_stream: AsyncStream[ChatCompletionChunk] = await client.chat.completions.create(
                    **request_data,
                    stream=True,
                    stream_options={"include_usage": True},
                )
            except Exception as e:
                logger.error(f"Error streaming Azure Chat Completions request: {describe_error(e)} with request data: {_request_excerpt(request_data)}")
                raise e
        return response_stream

    @trace_method
    async def request_embeddings(self, inputs: List[str], embedding_config: EmbeddingConfig) -> List[List[float]]:
        """Request embeddings given texts and embedding config"""
        # Embedding configs carry no provider category: server credentials only.
        api_key, base_url, api_version = self._resolve_credentials(None, None, None, None)

        if self._is_v1_endpoint(base_url):
            client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=provider_async_http_client())
        else:
            client = AsyncAzureOpenAI(api_key=api_key, api_version=api_version, azure_endpoint=base_url, http_client=provider_async_http_client())

        response = await client.embeddings.create(model=embedding_config.embedding_model, input=inputs)

        # TODO: add total usage
        return [r.embedding for r in response.data]
