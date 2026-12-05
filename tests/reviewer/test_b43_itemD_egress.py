"""The egress check decodes embedded IPv4 (NAT64 64:ff9b::/96 and
IPv4-mapped ::/96) before judging: an internal IPv4 address encoded in
IPv6 must not walk past the gate. Plain IPv6 globals still pass."""

import pytest

from letta.helpers.url_validation import check_resolved_addresses


def test_nat64_embedding_loopback_is_refused():
    """64:ff9b::7f00:1 embeds 127.0.0.1: refused (ipaddress .is_global
    would pass it — the bypass). The message carries the address."""
    with pytest.raises(ValueError) as exc:
        check_resolved_addresses("nat64-host.example", ["64:ff9b::7f00:1"])
    assert "64:ff9b::7f00:1" in str(exc.value)


def test_nat64_embedding_internal_range_refused():
    """64:ff9b::0a00:0001 embeds 10.0.0.1: refused."""
    with pytest.raises(ValueError):
        check_resolved_addresses("nat64-host.example", ["64:ff9b::a00:1"])


def test_ipv4_mapped_loopback_refused():
    """::ffff:127.0.0.1 (the ::/96 mapped form): refused."""
    with pytest.raises(ValueError):
        check_resolved_addresses("mapped-host.example", ["::ffff:127.0.0.1"])


def test_nat64_embedding_public_ip_passes():
    """64:ff9b::0808:0808 embeds 8.8.8.8 (public): passes — the NAT64
    prefix itself is legitimate on IPv6-only networks."""
    check_resolved_addresses("nat64-public.example", ["64:ff9b::808:808"])


def test_plain_ipv6_global_still_passes():
    check_resolved_addresses("v6.example", ["2606:4700::6810:84e5"])


def test_plain_ipv6_loopback_still_refused():
    with pytest.raises(ValueError):
        check_resolved_addresses("v6.example", ["::1"])


def test_6to4_prefix_still_refused():
    """2002::/16 (6to4) embeds IPv4 too but was already refused (its
    is_global is False in Python's ipaddress): stays refused."""
    with pytest.raises(ValueError):
        check_resolved_addresses("6to4.example", ["2002:7f00:1::1"])
