"""API endpoints for managing per-agent tool call policies.

Tool call policies are the security boundary between the LLM's tool
decisions and the server's execution. They define which tools are
denied, which require human approval, and which are allowed by default.

The policy is stored in a separate table (tool_call_policies), not on
the agent state, to avoid modifying shared schema files.

Full API exposure: all 5 ToolCallPolicy fields are available through
the API (denied_tools, approval_required_tools, rules,
max_calls_per_tool, defaults). The PUT endpoint replaces the entire
policy. The PATCH endpoint merges partial updates. The evaluate
endpoint dry-runs a tool call against the current policy.
"""

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from letta.security.policy import (
    LoopDetectionConfig,
    PolicyAction,
    PolicyCondition,
    PolicyDefaults,
    PolicyRule,
    ToolCallPolicy,
)
from letta.server.rest_api.dependencies import HeaderParams, get_headers, get_letta_server
from letta.server.server import SyncServer

router = APIRouter(prefix="/agents", tags=["agent-policies"])


# ---------------------------------------------------------------------------
# API schemas — mirror the policy types but exclude cached regex fields
# ---------------------------------------------------------------------------


class PolicyConditionRequest(BaseModel):
    """API schema for a policy condition."""

    field: str = Field(description="Dot-path: 'tool_name', 'tool_args.query', 'tool_call_count'")
    operator: str = Field(description="Comparison operator: eq, ne, gt, lt, gte, lte, in, not_in, matches, contains")
    value: Any = Field(description="Value to compare against")


class PolicyRuleRequest(BaseModel):
    """API schema for a policy rule.

    Excludes the cached _compiled_pattern and _compiled_condition_pattern
    fields from the internal PolicyRule model.
    """

    name: str = Field(description="Human-readable rule name")
    condition: PolicyConditionRequest = Field(description="When this rule fires")
    action: str = Field(description="Action: allow, deny, require_approval, audit")
    priority: int = Field(default=0, description="Higher priority rules override lower ones")
    message: Optional[str] = Field(default=None, description="Human-readable explanation")
    pattern: Optional[str] = Field(default=None, description="Regex pattern for action params (Agent OS compatible)")


class PolicyDefaultsRequest(BaseModel):
    """API schema for default policy settings."""

    action: str = Field(default="allow", description="Default action when no rule matches")
    max_tool_calls: Optional[int] = Field(default=None, description="Global per-run tool call limit")
    max_tokens: Optional[int] = Field(default=None, description="Token limit (future)")
    timeout_seconds: Optional[int] = Field(default=None, description="Timeout limit (future)")


class LoopDetectionRequest(BaseModel):
    """API schema for loop detection configuration.

    enabled defaults to True at the API layer: PUTting a loop_detection
    block means you want it ON. The internal default stays False for the
    no-config case — an API default of False would re-ship the silently
    decorative control.
    """

    enabled: bool = Field(default=True, description="Enable tool loop detection.")
    window: int = Field(default=5, ge=2, description="Number of recent tool calls to examine.")
    threshold: int = Field(default=3, ge=2, description="Identical calls within the window that triggers a denial.")
    model_config = ConfigDict(extra="forbid")  # window_size -> loud 422, not silent ignore


class ToolCallPolicyRequest(BaseModel):
    """Request body for creating or replacing a tool call policy."""

    denied_tools: list[str] = Field(default_factory=list, description="Tools that are always denied.")
    approval_required_tools: list[str] = Field(default_factory=list, description="Tools that require human approval.")
    rules: list[PolicyRuleRequest] = Field(default_factory=list, description="Ordered list of policy rules.")
    max_calls_per_tool: dict[str, int] = Field(default_factory=dict, description="Per-tool per-run call limit.")
    defaults: Optional[PolicyDefaultsRequest] = Field(default=None, description="Default policy settings.")
    loop_detection: Optional[LoopDetectionRequest] = Field(
        default=None, description="Tool loop detection configuration (same tool + same args repeated)."
    )


class ToolCallPolicyPatchRequest(BaseModel):
    """Request body for partially updating a tool call policy.

    All fields are Optional. Only fields that are explicitly set (not None)
    will be merged into the existing policy. To clear a field, use PUT
    with the full policy instead of PATCH.
    """

    denied_tools: Optional[list[str]] = Field(default=None, description="Tools that are always denied. None = no change.")
    approval_required_tools: Optional[list[str]] = Field(default=None, description="Tools that require human approval. None = no change.")
    rules: Optional[list[PolicyRuleRequest]] = Field(default=None, description="Policy rules. None = no change.")
    max_calls_per_tool: Optional[dict[str, int]] = Field(default=None, description="Per-tool per-run call limit. None = no change.")
    defaults: Optional[PolicyDefaultsRequest] = Field(default=None, description="Default policy settings. None = no change.")
    loop_detection: Optional[LoopDetectionRequest] = Field(
        default=None, description="Tool loop detection configuration. None = no change."
    )


class EvaluateRequest(BaseModel):
    """Request body for the policy evaluate endpoint."""

    tool_name: str = Field(..., description="Name of the tool to evaluate")
    tool_args: Optional[dict] = Field(default=None, description="Tool arguments (as JSON dict)")


class PolicyConditionResponse(BaseModel):
    """API response schema for a policy condition."""

    field: str
    operator: str
    value: Any


class PolicyRuleResponse(BaseModel):
    """API response schema for a policy rule.

    Excludes the cached _compiled_pattern and _compiled_condition_pattern
    fields from the internal PolicyRule model.
    """

    name: str
    condition: PolicyConditionResponse
    action: str
    priority: int = 0
    message: Optional[str] = None
    pattern: Optional[str] = None


class PolicyDefaultsResponse(BaseModel):
    """API response schema for default policy settings."""

    action: str = "allow"
    max_tool_calls: Optional[int] = None
    max_tokens: Optional[int] = None
    timeout_seconds: Optional[int] = None


class LoopDetectionResponse(BaseModel):
    """API response schema for loop detection configuration."""

    enabled: bool
    window: int
    threshold: int


class ToolCallPolicyResponse(BaseModel):
    """Response body for tool call policy endpoints."""

    agent_id: str = Field(..., description="Agent ID")
    denied_tools: list[str] = Field(default_factory=list, description="Denied tools")
    approval_required_tools: list[str] = Field(default_factory=list, description="Tools requiring approval")
    rules: list[PolicyRuleResponse] = Field(default_factory=list, description="Policy rules")
    max_calls_per_tool: dict[str, int] = Field(default_factory=dict, description="Per-tool per-run call limit")
    defaults: Optional[PolicyDefaultsResponse] = Field(default=None, description="Default policy settings")
    loop_detection: Optional[LoopDetectionResponse] = Field(default=None, description="Tool loop detection configuration")


class PolicyDecisionResponse(BaseModel):
    """Response body for the policy evaluate endpoint."""

    allowed: bool = Field(..., description="Whether the tool call would be allowed")
    action: str = Field(..., description="The action that would be taken")
    matched_rule: Optional[str] = Field(default=None, description="Name of the matched rule, if any")
    reason: str = Field(..., description="Why this decision would be made")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_policy_condition(req: PolicyConditionRequest) -> PolicyCondition:
    """Convert API condition to internal PolicyCondition."""
    return PolicyCondition(
        field=req.field,
        operator=req.operator,
        value=req.value,
    )


def _to_policy_rule(req: PolicyRuleRequest) -> PolicyRule:
    """Convert API rule to internal PolicyRule.

    Validates regex patterns before construction to give clear API errors.
    Errors include the rule name so consumers can identify the offending rule.
    """
    from letta.security.policy import validate_regex_pattern

    # Validate regex patterns at the API boundary
    if req.pattern is not None:
        try:
            validate_regex_pattern(req.pattern)
        except ValueError as e:
            raise ValueError(f"Rule '{req.name}': {e}") from e
    if req.condition.operator == "matches" and isinstance(req.condition.value, str):
        try:
            validate_regex_pattern(req.condition.value)
        except ValueError as e:
            raise ValueError(f"Rule '{req.name}': {e}") from e

    return PolicyRule(
        name=req.name,
        condition=_to_policy_condition(req.condition),
        action=PolicyAction(req.action),
        priority=req.priority,
        message=req.message,
        pattern=req.pattern,
    )


def _to_policy_defaults(req: PolicyDefaultsRequest) -> PolicyDefaults:
    """Convert API defaults to internal PolicyDefaults."""
    return PolicyDefaults(
        action=PolicyAction(req.action),
        max_tool_calls=req.max_tool_calls,
        max_tokens=req.max_tokens,
        timeout_seconds=req.timeout_seconds,
    )


def _to_loop_detection(req: Optional[LoopDetectionRequest]) -> Optional[LoopDetectionConfig]:
    """Convert API loop detection config to the internal model (all three fields)."""
    if req is None:
        return None
    return LoopDetectionConfig(enabled=req.enabled, window=req.window, threshold=req.threshold)


def _refuse_app_loop_detection_opt_out(http_request: Request, loop_detection: Optional[LoopDetectionRequest]) -> None:
    """Disabling loop detection is a security opt-out: only the admin
    credential may do it. An app's disable attempt gets 403. Import and
    template paths do not copy policies in this codebase, so the field
    simply never reaches them."""
    if loop_detection is None or loop_detection.enabled:
        return
    principal = getattr(http_request.state, "principal", None)
    if principal is None or getattr(principal, "kind", None) != "admin":
        raise HTTPException(status_code=403, detail="security opt-outs need the admin credential")


async def _record_loop_detection_opt_out(agent_id: str, actor, policy: ToolCallPolicy) -> None:
    """Keep the provenance row in step with the stored policy: an admin
    disable UPSERTS the 'loop_detection_off' override (audited — a
    repeated disable updates the row, never a 500); any enable revokes
    it, so a later app-written disable cannot inherit the admin's
    authorisation. Called only when the request itself sets
    loop_detection; other PATCH fields leave the row untouched."""
    from letta.orm.app_security_managers import AgentSecurityOverrideManager
    from letta.security.audit import AuditLogger

    manager = AgentSecurityOverrideManager()
    disabling = policy.loop_detection is not None and not policy.loop_detection.enabled
    if disabling:
        await manager.upsert(agent_id=agent_id, kind="loop_detection_off", value={"enabled": False}, set_by="admin")
        await AuditLogger().log(
            agent_id=agent_id,
            organization_id=getattr(actor, "organization_id", None),
            event_type="loop_detection_opt_out_recorded",
            event_data={"set_by": "admin"},
            actor_id=getattr(actor, "id", None),
            principal_id="admin",
            principal_scope="deployment",
        )
    else:
        await manager.revoke(agent_id=agent_id, kind="loop_detection_off")


def refuse_app_validation_opt_out(http_request, metadata) -> None:
    """v0.16.44: a validation opt-out is a security opt-out — admin-only.

    Runs BEFORE any write: an app credential setting
    ``enable_content_validation: false`` gets 403 "security opt-outs
    need the admin credential" and no agent is created or changed. An
    admin (or a request without the key) passes. Import, clone and
    template paths never reach here — they ignore the field and log
    it."""
    from fastapi import HTTPException

    if not metadata or "enable_content_validation" not in metadata:
        return
    if metadata.get("enable_content_validation") is False:
        principal = getattr(getattr(http_request, "state", None), "principal", None)
        if principal is None or getattr(principal, "kind", None) != "admin":
            raise HTTPException(status_code=403, detail="security opt-outs need the admin credential")


async def record_validation_opt_out(metadata, agent_id: str, actor=None, principal_storage=None) -> None:
    """The provenance half, AFTER the write it belongs to succeeded: an
    admin disable upserts the audited ``content_validation_off``
    override row (the kind the landed migration carried explicit
    pre-.44 opt-outs over as), repeated writes update and never 500; a
    revoke (an admin ``true``, or an app ``true`` — an app may
    tighten) removes the row and audits the re-enable, naming whoever
    made it: `principal_storage` is the storage form
    principal_storage_id() returns ('admin', 'app:<app_id>' or None);
    None (public or no principal) records `unknown` — never `admin`.
    Metadata without the key leaves the row untouched."""
    from letta.orm.app_security_managers import AgentSecurityOverrideManager
    from letta.security.audit import AuditLogger

    if not metadata or "enable_content_validation" not in metadata:
        return
    requested_off = metadata.get("enable_content_validation") is False
    manager = AgentSecurityOverrideManager()
    if requested_off:
        await manager.upsert(agent_id=agent_id, kind="content_validation_off", value={"enabled": False}, set_by="admin")
        await AuditLogger().log(
            agent_id=agent_id,
            organization_id=getattr(actor, "organization_id", None),
            event_type="validation_opt_out_recorded",
            event_data={"set_by": "admin"},
            actor_id=getattr(actor, "id", None),
            principal_id="admin",
            principal_scope="deployment",
        )
    else:
        set_by = principal_storage or "unknown"
        # the event names the app by its id, as every other event does
        by_app = set_by.startswith("app:")
        await manager.revoke(agent_id=agent_id, kind="content_validation_off")
        await AuditLogger().log(
            agent_id=agent_id,
            organization_id=getattr(actor, "organization_id", None),
            event_type="validation_opt_out_revoked",
            event_data={"set_by": set_by},
            actor_id=getattr(actor, "id", None),
            principal_id=set_by.removeprefix("app:") if by_app or set_by == "admin" else None,
            principal_scope="app" if by_app else ("deployment" if set_by == "admin" else None),
        )


def _to_policy(request: ToolCallPolicyRequest) -> ToolCallPolicy:
    """Convert a full API request to an internal ToolCallPolicy."""
    return ToolCallPolicy(
        denied_tools=request.denied_tools,
        approval_required_tools=request.approval_required_tools,
        rules=[_to_policy_rule(r) for r in request.rules],
        max_calls_per_tool=request.max_calls_per_tool,
        defaults=_to_policy_defaults(request.defaults) if request.defaults else None,
        loop_detection=_to_loop_detection(request.loop_detection),
    )


def _to_response(agent_id: str, policy: ToolCallPolicy) -> ToolCallPolicyResponse:
    """Convert an internal ToolCallPolicy to an API response."""
    defaults_resp = None
    if policy.defaults is not None:
        defaults_resp = PolicyDefaultsResponse(
            action=policy.defaults.action.value,
            max_tool_calls=policy.defaults.max_tool_calls,
            max_tokens=policy.defaults.max_tokens,
            timeout_seconds=policy.defaults.timeout_seconds,
        )

    loop_resp = None
    if policy.loop_detection is not None:
        loop_resp = LoopDetectionResponse(
            enabled=policy.loop_detection.enabled,
            window=policy.loop_detection.window,
            threshold=policy.loop_detection.threshold,
        )

    return ToolCallPolicyResponse(
        agent_id=agent_id,
        denied_tools=policy.denied_tools,
        approval_required_tools=policy.approval_required_tools,
        rules=[
            PolicyRuleResponse(
                name=r.name,
                condition=PolicyConditionResponse(
                    field=r.condition.field,
                    operator=r.condition.operator.value,
                    value=r.condition.value,
                ),
                action=r.action.value,
                priority=r.priority,
                message=r.message,
                pattern=r.pattern,
            )
            for r in policy.rules
        ],
        max_calls_per_tool=policy.max_calls_per_tool,
        defaults=defaults_resp,
        loop_detection=loop_resp,
    )


async def _load_policy(agent_id: str, actor) -> ToolCallPolicy:
    """Load the policy for an agent from the DB. Returns default if none exists."""
    from sqlalchemy import select

    from letta.orm.tool_call_policy import ToolCallPolicyModel
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    _org_id = actor.organization_id

    async with db_registry.async_session() as session:
        stmt = select(ToolCallPolicyModel).where(
            ToolCallPolicyModel.agent_id == agent_id,
            ToolCallPolicyModel.organization_id == _org_id,
        )
        result = await session.execute(stmt)
        policy_model = result.scalar_one_or_none()

    if policy_model and policy_model.policy:
        return ToolCallPolicy(**policy_model.policy)
    return ToolCallPolicy()  # default: allow all


async def _save_policy(agent_id: str, actor, policy: ToolCallPolicy, method: str, attribution) -> None:
    """Save a policy to the DB. Creates or updates.

    v0.16.37: every mutation is audited — a policy change is a
    security-relevant event (a deny rule removed is an attack the old
    policy would have stopped). The audit event is written AFTER the save
    commits, in its own session: audit_log is fail-open by design (never
    raises), and a swallowed flush failure inside the save's transaction
    would poison the commit and lose the policy itself. Event > no event,
    but never at the cost of the save.
    """
    from sqlalchemy import select
    from sqlalchemy.exc import IntegrityError

    from letta.orm.tool_call_policy import ToolCallPolicyModel
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    _org_id = actor.organization_id
    policy_dict = policy.model_dump()

    async def _create_or_update() -> None:
        async with db_registry.async_session() as session:
            stmt = select(ToolCallPolicyModel).where(
                ToolCallPolicyModel.agent_id == agent_id,
                ToolCallPolicyModel.organization_id == _org_id,
            )
            result = await session.execute(stmt)
            policy_model = result.scalar_one_or_none()

            if policy_model:
                policy_model.policy = policy_dict
            else:
                policy_model = ToolCallPolicyModel(
                    agent_id=agent_id,
                    organization_id=_org_id,
                    policy=policy_dict,
                )
                session.add(policy_model)

            await session.flush()

    # v0.16.42: one policy per agent (UNIQUE agent_id). Two concurrent first saves
    # used to insert two rows, after which the agent failed closed to deny-all and its
    # policy could not be read, saved or deleted. Now the losing insert fails on the
    # constraint (its transaction is rolled back) and is retried once: the retry finds
    # the winner's row and updates it, so the later save wins, as for any two saves.
    try:
        await _create_or_update()
    except IntegrityError:
        await _create_or_update()

    # Audit the mutation (fail-open; see docstring for ordering rationale)
    from letta.security.audit import AuditLogger
    from letta.security.audit_helpers import log_policy_updated

    await log_policy_updated(
        AuditLogger(),
        agent_id,
        actor,
        policy.model_dump(),
        method,
        attribution=attribution,
    )


async def _verify_agent_access(agent_id: str, server: SyncServer, actor) -> None:
    """Verify the agent exists and the user has access. Raises 404 if not."""
    try:
        await server.agent_manager.get_agent_by_id_async(agent_id=agent_id, actor=actor)
    except Exception:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found")


async def _resolve_agent_at_deployment_scope(agent_id: str) -> str:
    """The admin-scope lookup for the opt-out routes: the agent by id
    with NO organization predicate. The admin (the server password's
    default user) lives in the default organization, and the agents
    that matter in this release belong to app organizations — the
    organization-scoped lookup would 404 every one of them. 404 only
    when the agent is absent or deleted. Returns the agent's
    organization_id so the audit event files under the agent's org, not
    the actor's."""
    from sqlalchemy import select

    from letta.orm.agent import Agent as AgentModel
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    async with db_registry.async_session() as session:
        row = (await session.execute(select(AgentModel).where(AgentModel.id == agent_id))).scalar_one_or_none()
    if row is None or getattr(row, "is_deleted", False):
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found")
    return row.organization_id


async def _set_stored_loop_detection(agent_id: str, agent_org_id: str, enabled: bool) -> Optional[dict]:
    """Make the toggle effective in the agent's stored policy: the
    disable only holds when the stored policy says loop detection is
    off AND the audited override row exists (the loader enforces both).
    The policy row is written under the agent's organization, so the
    agent's own runtime actor (the app's organization) reads it."""
    from sqlalchemy import select

    from letta.orm.tool_call_policy import ToolCallPolicyModel
    from letta.security.policy import LoopDetectionConfig, ToolCallPolicy
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    async with db_registry.async_session() as session:
        # agent_id is the unique key (uq_tool_call_policies_agent_id):
        # selecting by agent and organization could miss a row stored
        # under another organization, and the insert would hit the
        # unique key and 500
        row = (
            await session.execute(select(ToolCallPolicyModel).where(ToolCallPolicyModel.agent_id == agent_id))
        ).scalar_one_or_none()
        base = ToolCallPolicy(**row.policy) if row and row.policy else ToolCallPolicy()
        if enabled:
            stored = base.loop_detection
            _defaults = LoopDetectionConfig()
            if stored is not None and (stored.window != _defaults.window or stored.threshold != _defaults.threshold):
                # the operator tuned the config: restore it enabled, so
                # enable keeps 10/6 — the tuning is not lost
                base.loop_detection = stored.model_copy(update={"enabled": True})
            else:
                # untuned: store None so the loader merges the deployment
                # default fresh with loop_detection_is_default=True (the
                # run-code gate's default-only path then honours the
                # operator's allow flag)
                base.loop_detection = None
        else:
            loop = base.loop_detection or LoopDetectionConfig()
            base.loop_detection = loop.model_copy(update={"enabled": False})
        base.loop_detection_is_default = False
        payload = base.model_dump()
        if row:
            row.policy = payload
            row.organization_id = agent_org_id
        else:
            session.add(ToolCallPolicyModel(agent_id=agent_id, organization_id=agent_org_id, policy=payload))
        await session.flush()
        return payload.get("loop_detection")


def _deployment_default_enabled() -> bool:
    """Whether the deployment's default loop-detection config says
    enabled: when the stored policy is untuned (loop_detection=None),
    the loader merges this default and the run-code gate refuses with
    it — so the enable route's effective state reports off."""
    from letta.security.policy import ToolCallPolicy

    _default = ToolCallPolicy.with_deployment_default_loop_detection({})
    return bool(_default.loop_detection is not None and _default.loop_detection.enabled)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/{agent_id}/policy",
    response_model=ToolCallPolicyResponse,
    operation_id="get_tool_call_policy",
)
async def get_tool_call_policy(
    agent_id: str,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """Get the tool call policy for an agent."""
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    await _verify_agent_access(agent_id, server, actor)
    policy = await _load_policy(agent_id, actor)
    return _to_response(agent_id, policy)


@router.put(
    "/{agent_id}/policy",
    response_model=ToolCallPolicyResponse,
    operation_id="update_tool_call_policy",
)
async def update_tool_call_policy(
    agent_id: str,
    request: ToolCallPolicyRequest,
    http_request: Request,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """Replace the tool call policy for an agent.

    This replaces the entire policy. To update individual fields without
    sending the full policy, use PATCH instead.
    """
    _refuse_app_loop_detection_opt_out(http_request, request.loop_detection)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    await _verify_agent_access(agent_id, server, actor)
    policy = _to_policy(request)
    await _save_policy(agent_id, actor, policy, method="put", attribution=headers.attribution)
    # a PUT always defines loop_detection: keep the provenance row in step
    await _record_loop_detection_opt_out(agent_id, actor, policy)
    return _to_response(agent_id, policy)


@router.patch(
    "/{agent_id}/policy",
    response_model=ToolCallPolicyResponse,
    operation_id="patch_tool_call_policy",
)
async def patch_tool_call_policy(
    agent_id: str,
    request: ToolCallPolicyPatchRequest,
    http_request: Request,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """Partially update the tool call policy for an agent.

    Merges the request fields into the existing policy. Only fields
    that are explicitly set (not None) are applied. To clear a field,
    use PUT with the full policy instead.
    """
    _refuse_app_loop_detection_opt_out(http_request, request.loop_detection)
    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    await _verify_agent_access(agent_id, server, actor)

    # Load existing policy
    existing = await _load_policy(agent_id, actor)

    # Merge: only overwrite fields that are explicitly set (not None)
    if request.denied_tools is not None:
        existing.denied_tools = request.denied_tools
    if request.approval_required_tools is not None:
        existing.approval_required_tools = request.approval_required_tools
    if request.rules is not None:
        existing.rules = [_to_policy_rule(r) for r in request.rules]
    if request.max_calls_per_tool is not None:
        existing.max_calls_per_tool = request.max_calls_per_tool
    if request.defaults is not None:
        existing.defaults = _to_policy_defaults(request.defaults)
    if request.loop_detection is not None:
        existing.loop_detection = _to_loop_detection(request.loop_detection)

    await _save_policy(agent_id, actor, existing, method="patch", attribution=headers.attribution)
    # touch the provenance row only when THIS request set loop_detection:
    # a PATCH of other fields must never re-run the admin-disable write
    # (an insert there would 500 or forge an admin audit event on an app
    # request)
    if request.loop_detection is not None:
        await _record_loop_detection_opt_out(agent_id, actor, existing)
    return _to_response(agent_id, existing)


@router.post(
    "/{agent_id}/policy/evaluate",
    response_model=PolicyDecisionResponse,
    operation_id="evaluate_tool_call_policy",
)
async def evaluate_tool_call_policy(
    agent_id: str,
    request: EvaluateRequest,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """Dry-run: evaluate a hypothetical tool call against the current policy.

    Takes a JSON body with tool_name and optional tool_args. Returns
    the decision (allowed, action, matched_rule, reason) without
    actually executing the tool call or recording it in the audit log.
    """
    from letta.security.policy import PolicyChecker

    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    await _verify_agent_access(agent_id, server, actor)

    policy = await _load_policy(agent_id, actor)
    checker = PolicyChecker(policy)

    eval_context = {
        "tool_name": request.tool_name,
        "tool_args": request.tool_args or {},
        "tool_call_count": 0,  # dry-run: no prior calls
        "actor_id": actor.id if actor else None,
        "agent_id": agent_id,
    }

    decision = checker.check(request.tool_name, eval_context=eval_context)

    return PolicyDecisionResponse(
        allowed=decision.allowed,
        action=decision.action,
        matched_rule=decision.matched_rule,
        reason=decision.reason,
    )


@router.delete(
    "/{agent_id}/policy",
    response_model=ToolCallPolicyResponse,
    operation_id="delete_tool_call_policy",
)
async def delete_tool_call_policy(
    agent_id: str,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """Delete the tool call policy for an agent (resets to allow all)."""
    from sqlalchemy import select

    from letta.orm.tool_call_policy import ToolCallPolicyModel
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    await _verify_agent_access(agent_id, server, actor)

    # Capture the policy being deleted for the audit trail (v0.16.37).
    # The plan asserted no DELETE endpoint existed — it does, and it is the
    # most dangerous mutation: it silently removes every deny rule.
    deleted_policy = await _load_policy(agent_id, actor)

    _org_id = actor.organization_id

    async with db_registry.async_session() as session:
        stmt = select(ToolCallPolicyModel).where(
            ToolCallPolicyModel.agent_id == agent_id,
            ToolCallPolicyModel.organization_id == _org_id,
        )
        result = await session.execute(stmt)
        policy_model = result.scalar_one_or_none()

        if policy_model:
            await session.delete(policy_model)
            await session.flush()

    # Audit the reset (fail-open, after commit — same rationale as _save_policy)
    from letta.security.audit import AuditLogger
    from letta.security.audit_helpers import log_policy_updated

    await log_policy_updated(
        AuditLogger(),
        agent_id,
        actor,
        deleted_policy.model_dump(),
        method="delete",
        attribution=headers.attribution,
    )

    # Return the default policy with all 5 fields
    return _to_response(agent_id, ToolCallPolicy())


class RunBudgetIncreaseRequest(BaseModel):
    """Admin-only request to raise an agent's run budget.

    The raised budget lives in the override row's value — never in agent
    metadata, which apps can write."""

    token_budget_run: int = Field(gt=0, description="The raised per-run token budget.")


class ContentValidationOptOutRequest(BaseModel):
    """The admin-scope content-validation opt-out body."""

    enabled: bool = Field(..., description="true enables content validation; false disables it (admin only).")


class LoopDetectionOptOutRequest(BaseModel):
    """The admin-scope loop-detection opt-out body."""

    enabled: bool = Field(..., description="true enables loop detection; false disables it (admin only).")


@router.put(
    "/{agent_id}/content_validation_opt_out",
    operation_id="set_content_validation_opt_out",
)
async def set_content_validation_opt_out(
    agent_id: str,
    request: ContentValidationOptOutRequest,
    http_request: Request,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """Turn an agent's content validation off or on (admin only). The
    override rows and audit events are the same ones today's metadata
    path writes; the default data plane denies the admin password, so
    this route is the opt-out path."""
    principal = getattr(http_request.state, "principal", None)
    if principal is None or getattr(principal, "kind", None) != "admin":
        raise HTTPException(status_code=403, detail="security opt-outs need the admin credential")

    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    agent_org_id = await _resolve_agent_at_deployment_scope(agent_id)

    from letta.orm.app_security_managers import AgentSecurityOverrideManager
    from letta.security.audit import AuditLogger

    manager = AgentSecurityOverrideManager()
    if request.enabled:
        await manager.revoke(agent_id=agent_id, kind="content_validation_off")
        await AuditLogger().log(
            agent_id=agent_id,
            organization_id=agent_org_id,
            event_type="validation_opt_out_revoked",
            event_data={"set_by": "admin", "enabled": True},
            actor_id=getattr(actor, "id", None),
            principal_id="admin",
            principal_scope="deployment",
        )
        return {"agent_id": agent_id, "enabled": True, "set_by": "admin"}
    row = await manager.upsert(agent_id=agent_id, kind="content_validation_off", value={"enabled": False}, set_by="admin")
    await AuditLogger().log(
        agent_id=agent_id,
        organization_id=agent_org_id,
        event_type="validation_opt_out_recorded",
        event_data={"set_by": "admin", "enabled": False},
        actor_id=getattr(actor, "id", None),
        principal_id="admin",
        principal_scope="deployment",
    )
    return {"agent_id": agent_id, "enabled": False, "set_by": row.set_by}


@router.put(
    "/{agent_id}/loop_detection_opt_out",
    operation_id="set_loop_detection_opt_out",
)
async def set_loop_detection_opt_out(
    agent_id: str,
    request: LoopDetectionOptOutRequest,
    http_request: Request,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """Disable or enable an agent's loop detection (admin only). The
    override rows and audit events are the same ones today's stored
    policy path writes."""
    principal = getattr(http_request.state, "principal", None)
    if principal is None or getattr(principal, "kind", None) != "admin":
        raise HTTPException(status_code=403, detail="security opt-outs need the admin credential")

    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    agent_org_id = await _resolve_agent_at_deployment_scope(agent_id)

    from letta.orm.app_security_managers import AgentSecurityOverrideManager
    from letta.security.audit import AuditLogger

    manager = AgentSecurityOverrideManager()
    if request.enabled:
        await manager.revoke(agent_id=agent_id, kind="loop_detection_off")
        await _set_stored_loop_detection(agent_id, agent_org_id, enabled=True)
        await AuditLogger().log(
            agent_id=agent_id,
            organization_id=agent_org_id,
            event_type="loop_detection_opt_out_revoked",
            event_data={"set_by": "admin", "enabled": True},
            actor_id=getattr(actor, "id", None),
            principal_id="admin",
            principal_scope="deployment",
        )
        _stored_loop = await _set_stored_loop_detection(agent_id, agent_org_id, enabled=True)
        _untuned_now = _stored_loop is None
        _effective = _deployment_default_enabled() if _untuned_now else True
        return {"agent_id": agent_id, "enabled": _effective, "set_by": "admin"}
    row = await manager.upsert(agent_id=agent_id, kind="loop_detection_off", value={"enabled": False}, set_by="admin")
    await _set_stored_loop_detection(agent_id, agent_org_id, enabled=False)
    await AuditLogger().log(
        agent_id=agent_id,
        organization_id=agent_org_id,
        event_type="loop_detection_opt_out_recorded",
        event_data={"set_by": "admin", "enabled": False},
        actor_id=getattr(actor, "id", None),
        principal_id="admin",
        principal_scope="deployment",
    )
    return {"agent_id": agent_id, "enabled": False, "set_by": row.set_by}


@router.put(
    "/{agent_id}/run_budget_increase",
    operation_id="set_run_budget_increase",
)
async def set_run_budget_increase(
    agent_id: str,
    request: RunBudgetIncreaseRequest,
    http_request: Request,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """Raise an agent's run budget (admin only, audited).

    Without the operator's LETTA_ALLOW_AGENT_BUDGET_INCREASE switch the
    row is stored but never honoured; with it, the run budget comes from
    this row instead of agent metadata."""
    principal = getattr(http_request.state, "principal", None)
    if principal is None or getattr(principal, "kind", None) != "admin":
        raise HTTPException(status_code=403, detail="budget increases need the admin credential")

    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    # the agent usually belongs to an app's organization, not the admin's
    agent_org_id = await _resolve_agent_at_deployment_scope(agent_id)

    from letta.orm.app_security_managers import AgentSecurityOverrideManager
    from letta.security.audit import AuditLogger

    row = await AgentSecurityOverrideManager().upsert(
        agent_id=agent_id,
        kind="budget_increase",
        value={"token_budget_run": request.token_budget_run},
        set_by="admin",
    )
    await AuditLogger().log(
        agent_id=agent_id,
        organization_id=agent_org_id,
        event_type="budget_increase_override_recorded",
        event_data={"token_budget_run": request.token_budget_run},
        actor_id=getattr(actor, "id", None),
        principal_id="admin",
        principal_scope="deployment",
    )
    return {"agent_id": agent_id, "token_budget_run": row.value.get("token_budget_run"), "set_by": row.set_by}


@router.delete(
    "/{agent_id}/run_budget_increase",
    operation_id="revoke_run_budget_increase",
)
async def revoke_run_budget_increase(
    agent_id: str,
    http_request: Request,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
):
    """Revoke a previously granted budget increase (admin only). The
    agent's run budget falls back to the deployment default and
    metadata rules on the next run."""
    principal = getattr(http_request.state, "principal", None)
    if principal is None or getattr(principal, "kind", None) != "admin":
        raise HTTPException(status_code=403, detail="budget increases need the admin credential")

    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)
    # the agent usually belongs to an app's organization, not the admin's
    agent_org_id = await _resolve_agent_at_deployment_scope(agent_id)

    from letta.orm.app_security_managers import AgentSecurityOverrideManager
    from letta.security.audit import AuditLogger

    await AgentSecurityOverrideManager().revoke(agent_id=agent_id, kind="budget_increase")
    await AuditLogger().log(
        agent_id=agent_id,
        organization_id=agent_org_id,
        event_type="budget_increase_override_revoked",
        event_data={},
        actor_id=getattr(actor, "id", None),
        principal_id="admin",
        principal_scope="deployment",
    )
    return {"agent_id": agent_id, "revoked": True}
