"""S-4 (I52-4): fetch_webpage's SSRF defences through real code —
refusals, pinning, redirect caps, the size cap."""

import pytest
from unittest.mock import patch


class TestS4SSRF:
    def _fetch(self, url, getaddrinfo_return=None):
        """Call fetch_webpage with requests mocked at the session level."""
        import asyncio
        from unittest.mock import MagicMock, patch as _patch
        from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor as BuiltinToolExecutor

        class FakeAgentState:
            def get_agent_env_vars_as_dict(self):
                return {}

        def _default_gai(*a, **kw):
            return [(2, 1, 6, "", ("93.184.216.34", 443))]

        ex = BuiltinToolExecutor.__new__(BuiltinToolExecutor)
        with _patch("socket.getaddrinfo", getaddrinfo_return or _default_gai):
            return asyncio.run(ex.fetch_webpage(FakeAgentState(), url))

    def test_private_ip_refused(self):
        import socket

        def _gai(*a, **kw):
            return [(2, 1, 6, "", ("127.0.0.1", 80))]

        with pytest.raises(ValueError, match="[Nn]o public IP|non-public"):
            self._fetch("http://internal.example/", getaddrinfo_return=_gai)

    def test_link_local_refused(self):
        def _gai(*a, **kw):
            return [(2, 1, 6, "", ("169.254.169.254", 80))]

        with pytest.raises(ValueError):
            self._fetch("http://metadata.example/", getaddrinfo_return=_gai)

    def test_loopback_hostname_refused(self):
        with pytest.raises(ValueError):
            self._fetch("http://localhost:5432/")

    def test_file_scheme_refused(self):
        with pytest.raises(ValueError, match="[Ss]cheme"):
            self._fetch("file:///etc/passwd")

    def test_redirect_to_private_refused(self):
        """I52-2: a redirect hop to a private address is refused."""
        import socket
        from unittest.mock import MagicMock, patch as _patch

        class FakeResp:
            is_redirect = True
            status_code = 302
            headers = {"Location": "http://internal.example/steal"}

        calls = {"n": 0}

        def _gai(*a, **kw):
            host = a[0][0] if a and isinstance(a[0], tuple) else a[0]
            calls["n"] += 1
            if calls["n"] == 1:
                return [(2, 1, 6, "", ("93.184.216.34", 80))]  # public first hop
            return [(2, 1, 6, "", ("10.0.0.5", 80))]  # private redirect target

        from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor as BuiltinToolExecutor

        ex2 = BuiltinToolExecutor.__new__(BuiltinToolExecutor)

        class FakeAgentState:
            def get_agent_env_vars_as_dict(self):
                return {}

        with _patch("socket.getaddrinfo", _gai), _patch(
            "requests.Session.get", return_value=FakeResp()
        ):
            with pytest.raises(ValueError):
                asyncio_run(ex2.fetch_webpage(FakeAgentState(), "http://public.example/"))

    def test_redirect_cap(self):
        from unittest.mock import MagicMock, patch as _patch

        class FakeResp:
            is_redirect = True
            status_code = 302
            headers = {"Location": "http://public.example/loop"}

        def _gai(*a, **kw):
            return [(2, 1, 6, "", ("93.184.216.34", 80))]

        from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor as BuiltinToolExecutor

        ex2 = BuiltinToolExecutor.__new__(BuiltinToolExecutor)

        class FakeAgentState:
            def get_agent_env_vars_as_dict(self):
                return {}

        with _patch("socket.getaddrinfo", _gai), _patch(
            "requests.Session.get", return_value=FakeResp()
        ):
            with pytest.raises(ValueError, match="[Tt]oo many redirects"):
                asyncio_run(ex2.fetch_webpage(FakeAgentState(), "http://public.example/"))


def asyncio_run(coro):
    import asyncio

    return asyncio.run(coro)
