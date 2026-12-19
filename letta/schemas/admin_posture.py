from pydantic import BaseModel, Field


class AdminPosture(BaseModel):
    """The deployment's detailed security posture (v0.16.44) — the
    fields `/v1/health` used to carry, moved behind the admin credential,
    plus the enforcement facts an operator needs. **No secret or key
    material ever appears here**: the leak scan in
    tests/security/test_admin_posture.py asserts it against every
    configured secret class."""

    version: str
    status: str

    # the fields moved from the public health schema
    sandbox_executor: str | None = None
    allow_unsandboxed: bool | None = None
    landlock_abi: int | None = None
    landlock_net_rules_enforced: bool | None = None
    audit_write_failures: int | None = None
    sandbox_reduced_isolation: bool | None = None

    # the derived public signal, repeated here for convenience
    sandbox_enforced: bool | None = None

    # the  enforcement facts
    secure_mode: bool = Field(description="The server requires authentication.")
    encryption: bool = Field(description="An encryption key is configured.")
    key_source: str = Field(description="Where the encryption key came from: env, file:<path>, or none — the label, never the material.")
    arg_validation_mode: str = Field(description="The tool-argument validation mode (audit or deny).")
    content_validation_default: bool = Field(description="Whether content/tool validation defaults on.")
    max_steps_ceiling: int = Field(description="The upper bound on requested agent step counts.")
    loop_stop_enabled: bool = Field(description="Whether the agent loop breaker is enabled.")
    tool_network_grants: int = Field(description="How many network grants are on the books (counts only, fail-open).")
    provider_trace_capture: bool = Field(
        description="Whether the raw provider request and response is recorded for each step. OFF by default.",
    )
    db_password_is_default: bool = Field(description="Whether the database password is the known compose default. The value and its length are never reported.")
    server_uid_matches_sandbox: bool | None = Field(None, description="The same-uid gate: the server uid equals the sandbox uid.")

    # the app-assertion audience: an identifier, not a secret — the leak
    # scan deliberately does not cover it
    deployment_id: str = Field(description="The `aud` an app's user assertion must carry. Shared by every replica; kept across backup/restore; a new database gets a new id.")
