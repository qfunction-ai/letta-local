"""v0.16.42: the image takes uv from a fixed version and digest, never a floating tag (reviewer)."""

import re
from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parents[2] / "Dockerfile"

# The uv used to write uv.lock (0.9.18), pinned by its multi-arch index digest.
UV_PIN = re.compile(r"^COPY --from=ghcr\.io/astral-sh/uv:0\.9\.18@sha256:[0-9a-f]{64} /uv /uvx /usr/local/bin/$", re.M)


def _text() -> str:
    return DOCKERFILE.read_text()


def test_no_floating_uv_image():
    assert "astral-sh/uv:latest" not in _text()


def test_uv_image_is_pinned_by_version_and_digest():
    assert len(UV_PIN.findall(_text())) == 1


def test_no_image_reference_uses_latest():
    refs = re.findall(r"(?:^FROM\s+|--from=)(\S+)", _text(), re.M)
    assert refs, "no image references found"
    assert [r for r in refs if r.endswith(":latest")] == []
