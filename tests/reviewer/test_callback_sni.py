"""Reviewer-authored (I72-1). Do not edit; report problems instead."""
import socket

import requests
import urllib3.util.connection as uconn
from requests.adapters import HTTPAdapter

from letta.services.tool_executor.builtin_tool_executor import _make_pinned_adapter


def test_https_pinned_conn_dials_ip_but_keeps_hostname_for_sni(monkeypatch):
    adapter = _make_pinned_adapter("93.184.216.34", "public.example", "https", HTTPAdapter)
    req = requests.Request("GET", "https://public.example/").prepare()
    pool = adapter.get_connection_with_tls_context(req, True)
    conn = pool.ConnectionCls(host="public.example", port=443)

    socks = []

    def fake_create_connection(*a, **k):  # no network
        s = socket.socket()
        socks.append(s)
        return s

    monkeypatch.setattr(uconn, "create_connection", fake_create_connection)
    conn._new_conn()
    for s in socks:
        s.close()

    assert conn._dns_host == "93.184.216.34", "must dial the pinned IP"
    # HTTPSConnection.connect() uses server_hostname, else self.host (== _dns_host) for SNI + cert checks
    assert (conn.server_hostname or conn.host) == "public.example", (
        f"SNI/cert name is {conn.server_hostname or conn.host!r}, expected the original hostname"
    )
