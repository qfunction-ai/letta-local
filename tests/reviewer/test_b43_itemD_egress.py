"""The egress judgment (is_public_for_egress) decodes embedded IPv4 and
refuses multicast/reserved/compat, and every egress site uses it: the
URL literal check, the resolved-address check, the message-helper image
guard, and the executor's pinned resolution."""

import socket

import pytest

from letta.helpers.url_validation import check_resolved_addresses, is_public_for_egress

# --- the judgment itself ---

def test_nat64_loopback_refused():
    with pytest.raises(ValueError):
        check_resolved_addresses("h", ["64:ff9b::7f00:1"])


def test_nat64_metadata_refused():
    """64:ff9b::a9fe:a9fe embeds 169.254.169.254 (the cloud metadata
    address): refused."""
    with pytest.raises(ValueError):
        check_resolved_addresses("h", ["64:ff9b::a9fe:a9fe"])


def test_compat_loopback_refused():
    """::7f00:1 is IPv4-compatible ::/96 (deprecated): refused outright —
    .is_global says True (the bypass)."""
    with pytest.raises(ValueError):
        check_resolved_addresses("h", ["::7f00:1"])


def test_compat_metadata_refused():
    """::a9fe:a9fe embeds 169.254.169.254: refused."""
    with pytest.raises(ValueError):
        check_resolved_addresses("h", ["::a9fe:a9fe"])


def test_mapped_internal_refused():
    """::ffff:10.0.0.1: refused."""
    with pytest.raises(ValueError):
        check_resolved_addresses("h", ["::ffff:10.0.0.1"])


def test_nat64_other_prefix_refused():
    """64:ff9b:1::7f00:1 is NOT the NAT64 /96 form (its is_global is
    False): refused as before."""
    with pytest.raises(ValueError):
        check_resolved_addresses("h", ["64:ff9b:1::7f00:1"])


def test_teredo_refused():
    """A Teredo address (2001:0:...): its is_global is False — refused as
    before."""
    with pytest.raises(ValueError):
        check_resolved_addresses("h", ["2001:0:4136:e378:8000:63bf:80ff:fffe"])


def test_multicast_refused():
    """ff0e::1 (multicast): refused via the helper's folded refusal."""
    assert is_public_for_egress("ff0e::1") is False
    with pytest.raises(ValueError):
        check_resolved_addresses("h", ["ff0e::1"])


def test_nat64_public_passes():
    """64:ff9b::808:808 embeds 8.8.8.8 (public): passes."""
    import ipaddress

    assert is_public_for_egress("64:ff9b::808:808") is True
    # sanity on the form: it IS the NAT64 /96 form (its top 96 bits match
    # 64:ff9b::'s top 96 bits)
    ip = ipaddress.IPv6Address("64:ff9b::808:808")
    assert int(ip) >> 32 == int(ipaddress.IPv6Address("64:ff9b::")) >> 32
    check_resolved_addresses("h", ["64:ff9b::808:808"])


def test_compat_public_control_refused():
    """::808:808 embeds a public IPv4 but is still ::/96 compat: refused
    outright (no legitimate public use)."""
    with pytest.raises(ValueError):
        check_resolved_addresses("h", ["::808:808"])


def test_plain_v6_global_passes():
    assert is_public_for_egress("2606:4700::6810:84e5") is True


def test_reserved_v6_refused():
    assert is_public_for_egress("100::1") is False


# --- the message-helper site (the image-fetch guard) ---

def test_message_helper_refuses_nat64_metadata(monkeypatch):
    """The image-fetch guard pins the connection to the resolved address;
    a NAT64 answer embedding the metadata IP must be refused by the
    shared judgment (it raises the helper's LettaImageFetchError, a
    ValueError subclass — assert the type + message)."""
    from letta.helpers import message_helper as mh

    infos = [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("64:ff9b::a9fe:a9fe", 443, 0, 0))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)
    from letta.errors import LettaImageFetchError

    with pytest.raises(LettaImageFetchError) as exc:
        mh._validate_image_fetch_address("http://rebind.example/img.png")
    assert "64:ff9b::a9fe:a9fe" in str(exc.value)


def test_message_helper_refuses_compat_metadata(monkeypatch):
    from letta.helpers import message_helper as mh

    infos = [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::a9fe:a9fe", 443, 0, 0))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)
    from letta.errors import LettaImageFetchError

    with pytest.raises(LettaImageFetchError) as exc:
        mh._validate_image_fetch_address("http://rebind.example/img.png")
    assert "::a9fe:a9fe" in str(exc.value)


# --- the executor site (_resolve_pinned) ---

def test_executor_pinned_mixed_list_pins_the_public_one(monkeypatch):
    """_resolve_pinned (module-level, extracted from fetch_webpage):
    a DNS answer mixing a NAT64-encoded metadata address with a public
    one pins the PUBLIC one."""
    from letta.services.tool_executor import builtin_tool_executor as bte

    infos = [
        (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("64:ff9b::a9fe:a9fe", 443, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 443)),
    ]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)
    pinned = bte._resolve_pinned("https://rebind.example/v1")
    assert pinned == "93.184.216.34"


def test_executor_pinned_all_internal_raises(monkeypatch):
    """An all-internal answer (a compat-encoded metadata address alone)
    pins nothing: raises."""
    from letta.services.tool_executor import builtin_tool_executor as bte

    infos = [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::a9fe:a9fe", 443, 0, 0))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)
    with pytest.raises(ValueError):
        bte._resolve_pinned("https://rebind.example/v1")


def test_executor_pinned_dual_stack_returns_the_ipv4(monkeypatch):
    """D-1 (a): a mixed public IPv4 + public IPv6 answer previously raised
    TypeError (the families don't compare under a bare sorted); the
    version-keyed sort pins the public IPv4."""
    from letta.services.tool_executor import builtin_tool_executor as bte

    infos = [
        (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("2606:4700::6810:84e5", 443, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 443)),
    ]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)
    pinned = bte._resolve_pinned("https://dual.example/v1")
    assert pinned == "93.184.216.34"


def test_executor_pinned_v6_only_returns_the_lowest(monkeypatch):
    """D-1 (b): only public IPv6 answers -> the lowest one (same-family
    comparison, unchanged behavior)."""
    from letta.services.tool_executor import builtin_tool_executor as bte

    infos = [
        (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("2606:4700::6810:84e5", 443, 0, 0)),
        (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("2606:4700::10", 443, 0, 0)),
    ]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)
    pinned = bte._resolve_pinned("https://v6.example/v1")
    assert pinned == "2606:4700::10"


def test_executor_pinned_v4_and_loopback_v6_pins_the_ipv4(monkeypatch):
    """D-1 (c): a public IPv4 + a loopback IPv6 (refused by the judgment)
    -> the IPv4."""
    from letta.services.tool_executor import builtin_tool_executor as bte

    infos = [
        (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::1", 443, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 443)),
    ]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)
    pinned = bte._resolve_pinned("https://mixed2.example/v1")
    assert pinned == "93.184.216.34"


# --- D-2: the deprecated / documentation IPv6 ranges ---


def test_fec0_site_local_refused():
    """fec0::/10 (deprecated site-local, RFC 3879): is_global allows it
    on 3.11-3.13 — refused explicitly."""
    assert is_public_for_egress("fec0::1") is False
    assert is_public_for_egress("feff::1") is False


def test_3fff_documentation_refused():
    """3fff::/20 (RFC 9637 documentation): is_global allows it on 3.12 —
    refused explicitly."""
    assert is_public_for_egress("3fff::1") is False
    assert is_public_for_egress("3fff:fff::1") is False


def test_2606_control_still_passes():
    """A real global address is unaffected by the new refusals."""
    assert is_public_for_egress("2606:4700::1") is True


# --- the compat rule, directly ---

def test_is_ipv4_compatible_direct():
    """The compat predicate itself: true for ::/96 with a nonzero
    embedded IPv4; false for ::, ::1, mapped, NAT64, and plain
    globals."""
    import ipaddress

    from letta.helpers.url_validation import _is_ipv4_compatible

    assert _is_ipv4_compatible(ipaddress.IPv6Address("::7f00:1")) is True
    assert _is_ipv4_compatible(ipaddress.IPv6Address("::a9fe:a9fe")) is True
    assert _is_ipv4_compatible(ipaddress.IPv6Address("::808:808")) is True
    assert _is_ipv4_compatible(ipaddress.IPv6Address("::")) is False
    assert _is_ipv4_compatible(ipaddress.IPv6Address("::1")) is False
    assert _is_ipv4_compatible(ipaddress.IPv6Address("::ffff:7f00:1")) is False
    assert _is_ipv4_compatible(ipaddress.IPv6Address("64:ff9b::7f00:1")) is False
    assert _is_ipv4_compatible(ipaddress.IPv6Address("2606:4700::6810:84e5")) is False


def test_compat_refusal_survives_relaxed_reserved(monkeypatch):
    """The compat refusal must NOT depend on Python's is_reserved flag:
    patch is_reserved to False and ::a9fe:a9fe is still refused (at
    997a818 the refusal came only from is_reserved — the RED)."""
    import ipaddress as _ipmod

    real = _ipmod.IPv6Address

    class _NoReservedIPv6(real):
        @property
        def is_reserved(self):
            return False

    monkeypatch.setattr(_ipmod, "IPv6Address", _NoReservedIPv6)
    assert is_public_for_egress("::a9fe:a9fe") is False
