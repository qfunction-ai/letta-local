"""HTTP clients for provider/model traffic: redirects are never
followed. A 3xx must not carry an app-configured or BYOK endpoint to
another host (the provider URL policy judges only the URL that was
configured, not wherever a redirect lands). The openai Default*
wrappers keep the SDK's own limits and timeouts; the bare httpx
variants serve the anthropic SDK, which takes httpx clients
directly."""

from openai import DefaultAsyncHttpxClient, DefaultHttpxClient


def provider_sync_http_client(**kwargs):
    """The sync client for the OpenAI-family SDKs."""
    return DefaultHttpxClient(follow_redirects=False, **kwargs)


def provider_async_http_client(**kwargs):
    """The async client for the OpenAI-family SDKs."""
    return DefaultAsyncHttpxClient(follow_redirects=False, **kwargs)


def provider_sync_httpx_client(**kwargs):
    """The sync httpx client for SDKs that take one directly."""
    import httpx

    return httpx.Client(follow_redirects=False, **kwargs)


def provider_async_httpx_client(**kwargs):
    """The async httpx client for SDKs that take one directly."""
    import httpx

    return httpx.AsyncClient(follow_redirects=False, **kwargs)
