"""Tests for Landlock detection-error propagation: when the Landlock
syscalls are rejected in a way that is not a plain not-available
(WrongKernelError), settings.landlock_available caches the error and
re-raises on every use, and settings.sandbox_type raises rather than
silently degrading to the LOCAL sandbox."""

import pytest

from letta.settings import tool_settings


class TestWrongKernelPropagation:
    """A detection failure (WrongKernelError) must surface, not degrade:
    settings.landlock_available caches the error and re-raises on every
    use, and sandbox_type raises rather than silently returning LOCAL."""

    def test_landlock_available_raises_when_detection_fails(self, monkeypatch):
        import letta.services.tool_sandbox._landlock_ctypes as LC

        def _raise():
            raise LC.WrongKernelError("landlock_create_ruleset returned errno 22 (EINVAL)")

        monkeypatch.setattr("letta.services.tool_sandbox._landlock_detect.detect_landlock_abi", _raise)
        monkeypatch.setattr(tool_settings, "_landlock_available_cache", None)
        with pytest.raises(LC.WrongKernelError, match="EINVAL"):
            tool_settings.landlock_available
        # and the error stays cached: every later use raises too
        with pytest.raises(LC.WrongKernelError):
            tool_settings.landlock_available

    def test_sandbox_type_raises_rather_than_returning_local(self, monkeypatch):
        import letta.services.tool_sandbox._landlock_ctypes as LC

        def _raise():
            raise LC.WrongKernelError("landlock_create_ruleset returned errno 22 (EINVAL)")

        monkeypatch.setattr("letta.services.tool_sandbox._landlock_detect.detect_landlock_abi", _raise)
        monkeypatch.setattr(tool_settings, "_landlock_available_cache", None)
        monkeypatch.setattr(tool_settings, "e2b_api_key", None)
        monkeypatch.setattr(type(tool_settings), "modal_sandbox_enabled", property(lambda self: False))
        with pytest.raises(LC.WrongKernelError):
            _ = tool_settings.sandbox_type

    def test_healthy_detection_still_caches_bool(self, monkeypatch):
        monkeypatch.setattr("letta.services.tool_sandbox._landlock_detect.detect_landlock_abi", lambda: 6)
        monkeypatch.setattr(tool_settings, "_landlock_available_cache", None)
        assert tool_settings.landlock_available is True
