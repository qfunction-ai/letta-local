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


def _transport_kwargs(timeout=None, limits=None):
    """Optional overrides shared by the sync and async factories. Callers
    that managed their own timeouts/limits (the batch agent) pass them here
    so moving to the factory does not silently change their behaviour."""
    kwargs = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    if limits is not None:
        kwargs["limits"] = limits
    return kwargs


def provider_sync_anthropic_client(timeout=None, limits=None):
    """The sync client for the Anthropic SDK family: the SDK's own
    DefaultHttpxClient subclass keeps the SDK's keepalive and limit
    defaults while turning redirects off."""
    from anthropic import DefaultHttpxClient

    return DefaultHttpxClient(follow_redirects=False, **_transport_kwargs(timeout, limits))


def provider_async_anthropic_client(timeout=None, limits=None):
    """The async client for the Anthropic SDK family (same reasoning)."""
    from anthropic import DefaultAsyncHttpxClient

    return DefaultAsyncHttpxClient(follow_redirects=False, **_transport_kwargs(timeout, limits))


def provider_async_mistral_client():
    """The async client for the Mistral SDK: its constructor takes any
    object satisfying its AsyncHttpClient protocol and otherwise builds a
    default httpx2.AsyncClient (mistralai 3.x depends on httpx2). The
    default is fine on redirects, but passing ours makes the guard
    explicit and keeps every provider path on a factory-built client: the
    SDK's retry and error wrapping are written against its own transport's
    exception types, so the client must be an httpx2 one."""
    import httpx2

    return httpx2.AsyncClient(follow_redirects=False)
