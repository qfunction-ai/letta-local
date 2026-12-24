"""Unix socket provider trace backend."""

import json
import os
import socket as socket_module
import threading
import time
from datetime import datetime, timezone
from typing import Any

from letta.log import get_logger
from letta.schemas.provider_trace import ProviderTrace
from letta.schemas.user import User
from letta.services.provider_trace_backends.base import ProviderTraceBackendClient

logger = get_logger(__name__)

# Protocol version for crouton communication.
# Bump this when making breaking changes to the record schema.
# Must match ProtocolVersion in apps/crouton/main.go.
# v2: Added user_id, compaction_settings (summarization), llm_config (non-summarization)
# v3: Increased buffer to 128MB, native sidecar for deterministic startup
# v4: the metadata-only record. The request, the response, the
# reasoning, the tool payloads and the free-text error are NO LONGER
# sent — the record keeps the ids, the tags, the source, the error type
# and the timing. The consumer must not expect the payload fields.
PROTOCOL_VERSION = 4


class SocketProviderTraceBackend(ProviderTraceBackendClient):
    """
    Store provider traces via Unix socket.

    Sends NDJSON telemetry records to a Unix socket. The receiving service
    (sidecar) is responsible for storage (e.g., GCS, S3, local filesystem).

    This is a write-only backend - reads are not supported.
    """

    def __init__(self, socket_path: str = "/var/run/telemetry/telemetry.sock"):
        self.socket_path = socket_path

    async def create_async(
        self,
        actor: User,
        provider_trace: ProviderTrace,
    ) -> ProviderTrace | None:
        self._send_to_crouton(provider_trace)

        # Return a ProviderTrace with the same ID for consistency across backends
        return ProviderTrace(
            id=provider_trace.id,
            step_id=provider_trace.step_id,
            request_json=provider_trace.request_json or {},
            response_json=provider_trace.response_json or {},
        )

    def create_sync(
        self,
        actor: User,
        provider_trace: ProviderTrace,
    ) -> ProviderTrace | None:
        self._send_to_crouton(provider_trace)
        return None

    async def get_by_step_id_async(
        self,
        step_id: str,
        actor: User,
    ) -> ProviderTrace | None:
        # Socket backend is write-only - reads should go through the storage backend directly.
        logger.warning("Socket backend does not support reads")
        return None

    @staticmethod
    def _build_record(provider_trace: ProviderTrace) -> dict[str, Any]:
        """The telemetry record: METADATA ONLY.

        The provider request, the response, the reasoning, the tool
        arguments and returns and the free-text error are NOT sent. The
        record says a call happened and how it ended — not what was
        said. The name-based redaction cannot do this job: free text (a
        prompt, a completion, a token pasted into a message, a canary)
        has no field name to match on, so the payload is DROPPED rather
        than redacted.

        Fails closed: if the record cannot be built, the caller sends
        nothing — a reduction error must never fall back to the raw
        payload.
        """
        response = provider_trace.response_json or {}

        # the error TYPE only — the error's text can carry the prompt
        error_type = response.get("error_type")
        if error_type is not None:
            error_type = str(error_type)[:200]

        return {
            "protocol_version": PROTOCOL_VERSION,
            "provider_trace_id": provider_trace.id,
            "agent_id": provider_trace.agent_id,
            "run_id": provider_trace.run_id,
            "step_id": provider_trace.step_id,
            "tags": provider_trace.agent_tags or [],
            "type": provider_trace.call_type or "agent_step",
            "source": provider_trace.source,
            "error_type": error_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            # v2 protocol fields
            "org_id": provider_trace.org_id,
            "user_id": provider_trace.user_id,
        }

    def _send_to_crouton(self, provider_trace: ProviderTrace) -> None:
        """Build the telemetry record and send it to the Crouton sidecar.

        The record build is a PURE function (testable without a socket),
        and the send goes through an INJECTABLE sender that runs OFF the
        event loop (the socket write has a 60-second timeout and its
        retries sleep — neither may block the event loop).
        """
        try:
            record = self._build_record(provider_trace)
        except Exception as e:
            # fail closed: a record that cannot be reduced is NOT sent
            logger.warning(f"Failed to build the telemetry record, nothing sent: {e}")
            return

        # the sender is injectable: the test replaces it and asserts the
        # exact record, with no thread and no socket
        sender = self._sender or self._send_in_background
        sender(record)

    # the injectable sender: None means the production path (a
    # background thread, off the event loop)
    _sender = None

    def _send_in_background(self, record: dict[str, Any]) -> None:
        """Fire-and-forget in a background thread (off the event loop)."""
        thread = threading.Thread(target=self._send_async, args=(record,), daemon=True)
        thread.start()

    def _send_async(self, record: dict[str, Any], max_retries: int = 3) -> None:
        """Send record to Unix socket (runs in background thread)."""
        base_delay = 0.5
        for attempt in range(max_retries):
            try:
                if not os.path.exists(self.socket_path):
                    if attempt < max_retries - 1:
                        time.sleep(base_delay * (2**attempt))
                        continue
                    logger.warning(f"Crouton socket not found at {self.socket_path} after {max_retries} attempts")
                    return

                with socket_module.socket(socket_module.AF_UNIX, socket_module.SOCK_STREAM) as sock:
                    sock.settimeout(60.0)  # Match crouton's connectionTimeout for large payloads
                    sock.connect(self.socket_path)
                    payload = json.dumps(record, default=str) + "\n"
                    sock.sendall(payload.encode())
                return
            except BrokenPipeError:
                if attempt < max_retries - 1:
                    time.sleep(base_delay * (2**attempt))
                    continue
                logger.warning(f"Failed to send telemetry to Crouton: broken pipe after {max_retries} attempts")
            except Exception as e:
                logger.warning(f"Failed to send telemetry to Crouton: {e}")
                return
