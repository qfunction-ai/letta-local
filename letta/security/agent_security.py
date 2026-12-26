"""Agent security lifecycle — init, load, and check functions.

Owns all security state management so that HIGH-activity shared agent
files (V1, V2, V3) don't store fork-local methods. The agent files
import this module and call its functions via delegation — one import
line, zero fork-local methods.

This follows the same pattern as agent_hardening.py and
step_recorder_integration.py: fork logic in a new module, shared
files get one import + one-liner calls.

Usage in agent files:
    from letta.security import agent_security as _sec
    _sec.init_agent_attributes(self)          # BaseAgent.__init__
    _sec.init_security(self)                  # BaseAgentV2._initialize_state
    await _sec.load_tool_call_policy(self)     # step start
    await _sec.load_canary(self)               # step start
    decision = await _sec.check_policy(self, name, args, step_id, run_id)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from letta.log import get_logger

if TYPE_CHECKING:
    from letta.agents.base_agent import BaseAgent
    from letta.agents.base_agent_v2 import BaseAgentV2
    from letta.agents.token_budget import TokenBudget
    from letta.security.policy import PolicyDecision, ToolCallPolicy

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Initialization — called once per agent construction
# ---------------------------------------------------------------------------


def init_agent_attributes(agent: "BaseAgent") -> None:
    """Initialize all fork-local attributes on a BaseAgent instance.

    Called from BaseAgent.__init__. Sets up observability recorders,
    security checkers, and hardening objects. Replaces ~30 lines of
    individual imports and assignments.
    """
    from letta.agents.circuit_breaker import AgentCircuitBreaker
    from letta.agents.token_budget import TokenBudget
    from letta.observability.agent_step_recorder import AgentStepRecorder
    from letta.observability.tool_call_recorder import ToolCallRecorder
    from letta.security.audit import AuditLogger
    from letta.security.canary import CanaryChecker
    from letta.security.policy import PolicyChecker

    # Observability
    agent.recorder = AgentStepRecorder()
    agent.tool_call_recorder = ToolCallRecorder()

    # Security
    agent.audit_logger = AuditLogger()
    agent.policy_checker = PolicyChecker()
    agent.canary_checker = CanaryChecker()
    # Hardening
    agent.token_budget = TokenBudget()
    agent.circuit_breaker = AgentCircuitBreaker()

    # Tool validation — on by default (the deployment's
    # content_validation_default; the per-step loader refines with the
    # admin-provenance content_validation_off row)
    from letta.settings import settings as _settings

    agent.tool_output_validation_enabled = _settings.content_validation_default
    agent.tool_arg_validation_enabled = _settings.content_validation_default
    # v0.16.34: action on flagged tool output (see init_security read)
    agent.tool_output_action = "warn"
    # v0.16.35: degenerate-generation watchdog (default off)
    agent.reasoning_watchdog = False


def init_security(agent: "BaseAgentV2") -> None:
    """Initialize security objects on a BaseAgentV2 instance.

    Called from _initialize_state() in V2/V3 subclasses. Replaces
    the old _initialize_security() method that was defined on
    BaseAgentV2.
    """
    from letta.observability.tool_call_recorder import ToolCallRecorder
    from letta.security.audit import AuditLogger
    from letta.security.canary import CanaryChecker
    from letta.security.policy import PolicyChecker

    agent.audit_logger = AuditLogger()
    agent.policy_checker = PolicyChecker()
    agent.canary_checker = CanaryChecker()
    agent.tool_call_recorder = ToolCallRecorder()

    # v0.16.44: validators are ON by default (in audit mode). The
    # constructor sets the deployment default synchronously; the
    # per-step loader (load_content_validation) refines it with the
    # admin-provenance validation_off override. Agent metadata no
    # longer decides: an app credential setting enable_content_validation
    # gets 403, and import/clone/template copies ignore the field.
    from letta.settings import settings as _settings

    agent.tool_arg_validation_enabled = _settings.content_validation_default
    agent.tool_output_validation_enabled = _settings.content_validation_default
    agent.arg_validation_mode = _settings.arg_validation_mode
    # v0.16.34: action on flagged tool output. "warn" (default) appends
    # the [SECURITY WARNING] and passes content through (today's
    # behavior); "strip" replaces content with a minimal stub; "error"
    # returns an error-status result naming the detection. In
    # strip/error, flagged text never enters the model's context.
    # v0.16.35: reasoning-generation watchdog — terminates degenerate
    # reasoning streams (consecutive-identical-token collapse). Opt-in.
    metadata = {}
    if hasattr(agent, "agent_state") and agent.agent_state:
        metadata = getattr(agent.agent_state, "metadata", {}) or {}
    agent.reasoning_watchdog = metadata.get("reasoning_watchdog", "off") == "on"

    _action = metadata.get("tool_output_action", "warn")
    if _action not in ("warn", "strip", "error"):
        import logging as _logging

        _logging.getLogger(__name__).warning(
            f"Unknown tool_output_action {(_action)!r}, falling back to 'warn'"
        )
        _action = "warn"
    agent.tool_output_action = _action


# ---------------------------------------------------------------------------
# Per-step loading — called at the start of each step/stream
# ---------------------------------------------------------------------------


async def content_validation_enabled(agent_state) -> bool:
    """v0.16.44: whether content/tool validation runs for this agent.

    The deployment default is settings.content_validation_default (the
    operator's off switch, warned once at startup). A
    content_validation_off override row disables for this agent — the
    landed migration carried every explicit enable_content_validation:
    false over as an admin row, the admin write path upserts and audits
    it, and re-enabling revokes it. Agent metadata never decides at
    runtime: copies made by import/clone/template are ignored."""
    from letta.settings import settings

    if not settings.content_validation_default:
        return False
    from letta.orm.app_security_managers import AgentSecurityOverrideManager

    agent_id = getattr(agent_state, "id", None) or getattr(agent_state, "agent_id", None)
    try:
        override = await AgentSecurityOverrideManager().get(agent_id, "content_validation_off")
    except Exception:
        # an unreadable provenance store counts as no row: the safe
        # direction keeps validation ON
        override = None
    if override is not None and getattr(override, "set_by", None) == "admin":
        return False
    return True


async def load_content_validation(agent) -> None:
    """Per-step loader: resolve the validation flags for this run from
    the deployment default plus the admin-provenance override."""
    agent_state = getattr(agent, "agent_state", None) or agent
    enabled = await content_validation_enabled(agent_state)
    agent.tool_arg_validation_enabled = enabled
    agent.tool_output_validation_enabled = enabled
    from letta.settings import settings

    agent.arg_validation_mode = settings.arg_validation_mode


def ignore_carried_validation_metadata(metadata: Optional[dict], origin: str) -> Optional[dict]:
    """v0.16.44: import, clone and template instantiation never carry the
    validation opt-out. The key is stripped from the metadata and the
    ignore is logged; the resolved flags come from the deployment
    default plus the admin-provenance validation_off row."""
    if not metadata or "enable_content_validation" not in metadata:
        return metadata
    cleaned = {k: v for k, v in metadata.items() if k != "enable_content_validation"}
    logger.warning(
        f"ignoring carried enable_content_validation={metadata.get('enable_content_validation')!r} on {origin}: "
        "validation opt-outs are admin-only provenance, not carried metadata"
    )
    return cleaned


def _inject_default_secret_rule(agent) -> None:
    """Inject a default CONTAINS_SECRET audit rule if the policy doesn't have one.

    v0.16.37: renamed from "secret-in-memory-write" to
    "secret-in-tool-args" — the rule's condition is on tool_args, NOT on
    tool category, so the old name lied about scope. The rule audits ANY
    tool call whose arguments contain a secret. It does NOT block — AUDIT
    is log-and-continue in the engine, so it never shadows deny rules
    below it. The model-facing warning text is gated to memory-write tools
   ; the event fires for every tool. Strict deployments can change
    the action to DENY or REQUIRE_APPROVAL.
    """
    from letta.security.policy import PolicyAction, PolicyCondition, PolicyOperator, PolicyRule

    # Check if a contains_secret rule already exists
    if hasattr(agent, "policy_checker") and agent.policy_checker.policy:
        for rule in agent.policy_checker.policy.rules:
            if rule.condition.operator == PolicyOperator.CONTAINS_SECRET:
                return  # already has one

    rule = PolicyRule(
        name="secret-in-tool-args",
        condition=PolicyCondition(
            field="tool_args",
            operator=PolicyOperator.CONTAINS_SECRET,
            value=True,
        ),
        action=PolicyAction.AUDIT,
        priority=90,
        message="Memory write contains what appears to be a secret. "
                "Consider storing credentials in the Credentials page instead.",
    )
    if hasattr(agent, "policy_checker"):
        agent.policy_checker.add_rule(rule)


async def load_tool_call_policy(agent) -> None:
    """Load the per-agent tool call policy from the DB.

    Called at the start of each step. Fails closed (deny all)
    if the load fails.

    Works with both BaseAgent and BaseAgentV2 — reads agent_id
    and actor from the agent object.
    """
    from letta.orm.tool_call_policy import ToolCallPolicyModel
    from letta.security.policy import ToolCallPolicy
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry
    from sqlalchemy import select

    try:
        async with db_registry.async_session() as session:
            stmt = select(ToolCallPolicyModel).where(
                ToolCallPolicyModel.agent_id == agent.agent_id,
                ToolCallPolicyModel.organization_id == agent.actor.organization_id,
            )
            result = await session.execute(stmt)
            policy_model = result.scalar_one_or_none()
            if policy_model and policy_model.policy:
                policy = ToolCallPolicy.with_deployment_default_loop_detection(policy_model.policy)
            else:
                policy = ToolCallPolicy.with_deployment_default_loop_detection(None)

            # A stored loop-detection disable counts only when an
            # agent_security_overrides row of kind 'loop_detection_off'
            # was written by the admin (the admin PUT/PATCH writes it,
            # audited). Earlier app-set disables and any future write
            # path without that row fall back to the deployment default.
            # An unreadable provenance store counts as no row: the safe
            # direction keeps the default loop detection ON.
            from letta.orm.app_security_managers import AgentSecurityOverrideManager

            try:
                override = await AgentSecurityOverrideManager().get(agent.agent_id, "loop_detection_off")
            except Exception:
                override = None
            policy, skipped = _apply_loop_detection_opt_out(policy, override)
            if skipped and hasattr(agent, "logger"):
                agent.logger.warning("stored loop-detection disable ignored: no admin override row; the deployment default applies")

            agent.policy_checker.update_policy(policy)
            # Inject default secret-detection rule if not present
            _inject_default_secret_rule(agent)
    except Exception as e:
        agent.logger.error(f"Failed to load tool call policy, denying all tools (fail-closed): {e}")
        agent.policy_checker.deny_all = True


def _apply_loop_detection_opt_out(policy: "ToolCallPolicy", override_row) -> tuple["ToolCallPolicy", bool]:
    """A stored loop-detection disable counts only when the override row
    (kind 'loop_detection_off') was written by the admin; the admin
    PUT/PATCH writes it, audited. Any other stored disable — earlier
    app-written policies or a future write path without the row — falls
    back to the deployment default. Returns (policy, skipped)."""

    if policy.loop_detection is not None and not policy.loop_detection.enabled:
        if override_row is None or getattr(override_row, "set_by", None) != "admin":
            # keep the stored policy's rules, denied tools and approvals;
            # replace only loop_detection with the deployment default
            # (marked default, as the merged configs are)
            from letta.security.policy import LoopDetectionConfig
            from letta.settings import settings

            raw = settings.default_loop_detection
            try:
                policy.loop_detection = LoopDetectionConfig(
                    # as in policy.py: a setting that is there is on
                    enabled=bool(raw.get("enabled", True)),
                    window=int(raw.get("window", 5)),
                    threshold=int(raw.get("threshold", 3)),
                )
                policy.loop_detection_is_default = True
            except (TypeError, ValueError):
                policy.loop_detection = LoopDetectionConfig(enabled=True)
                policy.loop_detection_is_default = True
            return policy, True
    return policy, False


async def load_canary(agent) -> None:
    """Load the canary value from the __canary__ memory block.

    Lazy creation: if the canary block doesn't exist, create it
    with a random value AND persist it to the DB. The canary is
    in place before any tool calls happen because step
    initialization runs before the LLM is called.

    Works with both BaseAgent (pass agent_state) and BaseAgentV2
    (uses self.agent_state).

    Canary opt-out (LETTA_CANARY_ENABLED=false): returns before any
    arming — no block creation, no value loading, and the fail-closed
    except path below (which arms a fresh in-memory canary on failure)
    is unreachable. Pre-existing __canary__ blocks remain as inert
    system-prompt text; all consumers (output_filter, streaming filter
    gate, CanaryChecker.check) are already inert on an unset value.
    """
    # MUST precede the try/except: the except path generates and arms a
    # fresh canary (fail-closed), so a guard inside the try would not
    # fully disable the subsystem.
    from letta.settings import settings

    if not settings.canary_enabled:
        return

    from letta.security.canary import CanaryChecker

    try:
        # BaseAgent passes agent_state separately; BaseAgentV2 uses self.agent_state
        agent_state = getattr(agent, "agent_state", None)
        if agent_state is None:
            # V1 path: agent_state is not stored on self, caller must set it
            # This shouldn't happen in practice — V1 always has agent_state
            # available at the call site
            return

        # v0.16.37: prefer the read_only canary when more than
        # one __canary__ block exists (pre-attach-guard data, or a payload with
        # two canary blocks). The framework's canary is read_only by
        # construction; a writable impostor is never preferred for arming.
        canary_block = None
        for block in agent_state.memory.blocks:
            if block.label == CanaryChecker.CANARY_BLOCK_LABEL:
                if getattr(block, "read_only", False):
                    canary_block = block
                    break
                if canary_block is None:
                    canary_block = block  # fallback: first canary, upgraded below

        if canary_block and canary_block.value:
            agent.canary_checker.update_canary(canary_block.value)
            # v0.16.33: __canary__ is framework-managed by construction — no
            # legitimate consumer reason for writability. Consumers that pass
            # canary blocks through the CreateAgent payload get read_only=False
            # (schema default), silently disarming BlockGuard. Upgrade at load
            # time catches every creation path regardless of what was sent.
            if not getattr(canary_block, "read_only", False):
                canary_block.read_only = True  # in-memory (arms THIS request's guards)
                try:
                    await _persist_canary_read_only(canary_block)
                except Exception as e:
                    agent.logger.warning(f"Failed to persist canary read_only upgrade (in-memory upgrade stands): {e}")
        else:
            # Lazy creation: create the canary block in DB and in-memory
            canary_value = CanaryChecker.generate_canary_value()
            await _create_canary_block(agent, agent_state, canary_value)
            agent.canary_checker.update_canary(canary_value)
    except Exception as e:
        agent.logger.error(f"Failed to load/create canary (fail-closed): {e}")
        # Keep the last known canary if we have one; otherwise generate
        # a fresh in-memory canary so the check still works (it just
        # won't match the system prompt canary, which is the best we
        # can do without DB access).
        if not agent.canary_checker.canary_value:
            agent.canary_checker.update_canary(CanaryChecker.generate_canary_value())


async def _persist_canary_read_only(block) -> None:
    """Persist the read_only upgrade for a __canary__ block (short session).

    Flush-inside-async-with — the established _create_canary_block pattern
    (context exit commits; the lazy-mint path's persistence proves it).
    Failure is caught by the caller: the in-memory upgrade stands (arms the
    tool-executor guard layer for the request); the DB write is for
    persistence only.
    """
    from letta.orm.block import Block as BlockModel
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry
    from sqlalchemy import select

    async with db_registry.async_session() as session:
        stmt = select(BlockModel).where(BlockModel.id == block.id)
        row = (await session.execute(stmt)).scalar_one_or_none()
        if row is not None and not row.read_only:
            row.read_only = True
            await session.flush()


async def _create_canary_block(agent, agent_state, canary_value: str) -> None:
    """Create and persist the __canary__ memory block in the DB.

    Also updates the in-memory agent_state so the canary appears
    in the system prompt on the next refresh.

    Internal to this module — not called directly by agent files.
    """
    from uuid import uuid4

    from letta.orm.block import Block as BlockModel
    from letta.security.canary import CanaryChecker
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry
    from sqlalchemy import select

    from letta.schemas.block import Block

    async with db_registry.async_session() as session:
        # Check if the block already exists in DB (race safety)
        stmt = select(BlockModel).where(
            BlockModel.label == CanaryChecker.CANARY_BLOCK_LABEL,
        ).join(
            BlockModel.agents
        ).where(
            BlockModel.agents.any(id=agent.agent_id),
        )
        result = await session.execute(stmt)
        existing = result.scalar_one_or_none()

        if existing:
            # Block exists in DB but wasn't in agent_state — load its value
            agent.canary_checker.update_canary(existing.value)
            # v0.16.33: same read_only upgrade on this path (session already open)
            if not existing.read_only:
                existing.read_only = True
                await session.flush()
            # Add to in-memory state if not already there
            if not any(b.label == CanaryChecker.CANARY_BLOCK_LABEL for b in agent_state.memory.blocks):
                pydantic_block = existing.to_pydantic()
                agent_state.memory.blocks.append(pydantic_block)
            return

        # Create new block in DB
        org_id = agent.actor.organization_id if agent.actor else None
        canary_block = BlockModel(
            id=f"block-{uuid4()}",
            organization_id=org_id,
            label=CanaryChecker.CANARY_BLOCK_LABEL,
            value=canary_value,
            read_only=True,
            description=CanaryChecker.CANARY_BLOCK_DESCRIPTION,
            limit=500,
        )
        session.add(canary_block)

        # Link block to agent via blocks_agents join table
        from letta.orm.agent import Agent as AgentModel
        agent_model = await session.get(AgentModel, agent.agent_id)
        if agent_model:
            agent_model.core_memory.append(canary_block)

        await session.flush()

        # Add to in-memory agent_state
        pydantic_block = Block(
            id=canary_block.id,
            label=CanaryChecker.CANARY_BLOCK_LABEL,
            value=canary_value,
            read_only=True,
            description=CanaryChecker.CANARY_BLOCK_DESCRIPTION,
        )
        agent_state.memory.blocks.append(pydantic_block)


# ---------------------------------------------------------------------------
# Policy checking — called per tool call
# ---------------------------------------------------------------------------


async def check_policy(
    agent,
    tool_name: str,
    tool_args: dict | None = None,
    step_id: str | None = None,
    run_id: str | None = None,
    waive_approval: bool = False,
) -> "PolicyDecision":
    """Check a tool call against the security policy with full context.

    Wraps ``agent.policy_checker.check()`` with the evaluation context
    so that agent files call this one-liner instead of building the
    context dict themselves.

    Replaces the duplicate _check_policy() methods on BaseAgent and
    BaseAgentV2, and the inline policy check in LettaAgent._step().
    """
    from letta.security.policy import PolicyDecision
    from letta.settings import settings

    # v0.16.44: tool-argument validation runs by default. The deployment
    # mode decides what a flag means: "audit" records
    # ARG_VALIDATION_FLAGGED and the call proceeds; "deny" is today's
    # refusal. A validator crash refuses under deny (fail closed) and
    # proceeds-with-event under audit.
    arg_mode = getattr(agent, "arg_validation_mode", None) or settings.arg_validation_mode
    if getattr(agent, "tool_arg_validation_enabled", False):
        from letta.security.tool_arg_validator import validate_tool_args
        tool_schema = None
        agent_state = getattr(agent, "agent_state", None)
        if agent_state is not None:
            target_tool = next((t for t in agent_state.tools if t.name == tool_name), None)
            if target_tool is not None:
                tool_schema = target_tool.args_json_schema or (
                    target_tool.json_schema.get("parameters") if target_tool.json_schema else None
                )
        try:
            validation_error = validate_tool_args(tool_name, tool_args or {}, tool_schema)
        except Exception as crash:
            logger.warning(f"Tool arg validation crashed: {crash}")
            from letta.security import audit_helpers as _ah
            await _ah.log_arg_validation_flagged(
                agent.audit_logger, agent.agent_id, agent.actor,
                tool_name, f"validator crashed: {crash}", step_id, run_id,
                validator_crashed=True,
                attribution=agent.attribution,
            )
            if arg_mode == "deny":
                await _ah.log_tool_denied(
                    agent.audit_logger, agent.agent_id, agent.actor,
                    tool_name, f"validator crashed: {crash}", step_id, run_id,
                    matched_rule="argument_validation_failed",
                    attribution=agent.attribution,
                )
                return PolicyDecision(
                    allowed=False,
                    action="deny",
                    matched_rule="argument_validation_failed",
                    reason=f"argument validation crashed: {crash}",
                    audit_entry={
                        "tool_name": tool_name,
                        "matched_rule": "argument_validation_failed",
                        "action": "deny",
                        "reason": f"argument validation crashed: {crash}",
                    },
                )
            validation_error = None
        if validation_error is not None:
            from letta.security import audit_helpers as _ah
            if arg_mode == "deny":
                await _ah.log_tool_denied(
                    agent.audit_logger, agent.agent_id, agent.actor,
                    tool_name, validation_error, step_id, run_id,
                    matched_rule="argument_validation_failed",
                    attribution=agent.attribution,
                )
                return PolicyDecision(
                    allowed=False,
                    action="deny",
                    matched_rule="argument_validation_failed",
                    reason=validation_error,
                    audit_entry={
                        "tool_name": tool_name,
                        "matched_rule": "argument_validation_failed",
                        "action": "deny",
                        "reason": validation_error,
                    },
                )
            # audit mode: record the flag, the call proceeds
            await _ah.log_arg_validation_flagged(
                agent.audit_logger, agent.agent_id, agent.actor,
                tool_name, validation_error, step_id, run_id,
                attribution=agent.attribution,
            )

    eval_context = {
        "tool_name": tool_name,
        "tool_args": tool_args or {},
        "tool_call_count": agent.policy_checker.get_call_count(tool_name),
        "actor_id": agent.actor.id if agent.actor else None,
        "agent_id": agent.agent_id,
    }
    decision = agent.policy_checker.check(tool_name, eval_context=eval_context, waive_approval=waive_approval)
    # Record the call for rate limiting if allowed
    if decision.allowed:
        agent.policy_checker.record_call(tool_name, tool_args)

    # v0.16.37: AUDIT is log-and-continue in the engine, so audit
    # matches arrive as decision.audit_entries REGARDLESS of the terminal
    # action (allow, deny, require_approval, or default). Log one event per
    # collected entry — a secret-bearing call that a deny rule then blocks
    # produces both the SECRET_DETECTED event and the denial.
    if decision.audit_entries:
        from letta.security import audit_helpers as _ah
        from letta.security.block_text import decode_memory_tool_args
        from letta.security.content_validator import ContentValidator
        from letta.security.secret_scanner import SecretPatternChecker
        tool_args = decode_memory_tool_args(tool_name, tool_args or {})

        # Determine the label for the audit event
        label = "unknown"
        for value in tool_args.values():
            if isinstance(value, str):
                result = SecretPatternChecker.check(value)
                if result is not None:
                    label = result
                    break

        # Determine the injection label for the audit event
        injection_label = "unknown"
        for value in tool_args.values():
            if isinstance(value, str):
                result = ContentValidator.check(value)
                if result is not None:
                    injection_label = result
                    break

        for entry in decision.audit_entries:
            matched_rule = entry.get("matched_rule") or "unnamed_audit_rule"
            operator = entry.get("operator", "")
            if operator == "contains_secret":
                await _ah.log_secret_detected(
                    agent.audit_logger, agent.agent_id, agent.actor,
                    tool_name, label, step_id, run_id,
                    matched_rule=matched_rule,
                    attribution=agent.attribution,
                )
            elif operator == "contains_injection":
                await _ah.log_injection_detected(
                    agent.audit_logger, agent.agent_id, agent.actor,
                    tool_name, injection_label, step_id, run_id,
                    matched_rule=matched_rule,
                    attribution=agent.attribution,
                )
            else:
                # Custom AUDIT rule — log the match itself
                await _ah.log_policy_audit_matched(
                    agent.audit_logger, agent.agent_id, agent.actor,
                    tool_name, matched_rule, step_id, run_id,
                    attribution=agent.attribution,
                )

        # (review): the model-facing warning text is appended ONLY for
        # memory-write tools. The event fires for every tool; the warning
        # fires where it changes behavior. Otherwise every UUID-bearing call
        # pollutes the model's context with warnings.
        from letta.security.audit import MEMORY_WRITE_TOOLS

        if tool_name in MEMORY_WRITE_TOOLS:
            decision.audit_warning = "\n".join(
                entry.get("reason") or f"Matched rule '{entry.get('matched_rule')}'"
                for entry in decision.audit_entries
            )
    return decision


# ---------------------------------------------------------------------------
# Token budget creation — called per step
# ---------------------------------------------------------------------------

# Only the operator's setting may raise or disable a run budget: a
# per-agent value above it is lowered to it, and a per-agent 0, a
# negative value, or a non-integer falls back to it and is logged.


def _typed_int(value) -> Optional[int]:
    """Accept only real integers (bool excluded). None passes through."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value <= 0:
        return None  # 0 and negatives are not budgets; the caller logs
    return value


def create_token_budget(
    agent_state,
    admin_increase: Optional[int] = None,
    compaction_trigger: Optional[int] = None,
) -> "TokenBudget":
    """Create a TokenBudget from agent metadata.

    Pure function — reads from agent_state.metadata and
    agent_state.llm_config.context_window. No self needed.

    The deployment default (settings) is ON. Agent metadata can only
    LOWER the run budget: a stored 0, a negative value, or a non-integer
    falls back to the deployment default (and is logged by the loader).
    An admin-written increase arrives through ``admin_increase`` — the
    value of an agent_security_overrides row of kind 'budget_increase'
    written by the admin (audited) — and replaces the run budget
    outright; metadata never raises a budget.

    Metadata keys:
    - token_budget_run: int — max cumulative tokens per run
    - token_budget_step: int | None — max tokens per single step
    - token_budget_context_ratio: float — fraction of context_window
      (clamped to <= 0.7)
    """
    import logging

    from letta.agents.token_budget import TokenBudget
    from letta.settings import settings

    metadata = getattr(agent_state, "metadata", None) or {}

    deployment_run = _typed_int(settings.default_token_budget_run)
    if deployment_run is None:
        deployment_run = None  # the operator disabled the budget (0)
    if settings.default_token_budget_run == 0:
        deployment_run = None

    raw_run = metadata.get("token_budget_run")
    typed_run = _typed_int(raw_run)
    if raw_run is not None and typed_run is None:
        logging.getLogger(__name__).warning(
            f"agent metadata token_budget_run={raw_run!r} is not a positive integer; using the deployment default"
        )

    if admin_increase is not None:
        max_run = admin_increase
    elif deployment_run is None:
        # the operator disabled the budget; metadata cannot reintroduce it
        max_run = None
    elif typed_run is None:
        max_run = deployment_run
    else:
        max_run = min(typed_run, deployment_run)

    raw_step = metadata.get("token_budget_step")
    typed_step = _typed_int(raw_step)
    if raw_step is not None and typed_step is None:
        logging.getLogger(__name__).warning(
            f"agent metadata token_budget_step={raw_step!r} is not a positive integer; ignoring it"
        )
    max_step = typed_step
    if max_step is not None and max_run is not None:
        max_step = min(max_step, max_run)

    explicit_ratio = "token_budget_context_ratio" in metadata
    raw_ratio = metadata.get("token_budget_context_ratio", 0.7)
    try:
        ratio = float(raw_ratio)
    except (TypeError, ValueError, OverflowError):
        ratio = 0.7
        explicit_ratio = False
    import math

    if not math.isfinite(ratio) or ratio <= 0:
        ratio = 0.7  # NaN survives min(); a non-finite or non-positive ratio fails open
        explicit_ratio = False
    else:
        # 0.7 is the highest limit there is: asking for it, or for more,
        # asks for nothing lower than the default
        explicit_ratio = explicit_ratio and ratio < 0.7
        ratio = min(ratio, 0.7)

    return TokenBudget(
        max_run_tokens=max_run,
        max_step_tokens=max_step,
        context_window_limit=agent_state.llm_config.context_window,
        context_window_ratio=ratio,
        # the ratio stop fires only at-or-above the compaction
        # trigger — the floor applies ONLY to the default (no explicit
        # per-agent ratio). An explicit app ratio is the app's deliberate
        # headroom and keeps its exact (clamped) value.
        compaction_trigger=None if explicit_ratio else compaction_trigger,
        context_ratio_is_explicit=explicit_ratio,
    )


# ---------------------------------------------------------------------------
# Run limits — wall clock + budget, one choke point for every step loop
# ---------------------------------------------------------------------------


@dataclass
class RunLimits:
    """Per-run limit context: created once at run start, checked every
    iteration of every step loop via :func:`check_run_limits`.

    ``shared`` runs (groups) pass one instance across participant agents
    so a group run is bounded as a whole, not per turn.
    """

    run_started_monotonic: float
    wall_clock_seconds: Optional[int]
    budget: Optional["TokenBudget"] = None
    shared: bool = False
    tripped_reason: Optional[str] = None

    def set_the_end_for_the_model(self) -> None:
        """The requests to the model end with the run at the latest."""
        from letta.llm_api.time_limit import THE_END_OF_THE_RUN

        THE_END_OF_THE_RUN.set(None if self.wall_clock_seconds is None else self.run_started_monotonic + self.wall_clock_seconds)

    @classmethod
    def for_run(cls, budget: Optional["TokenBudget"] = None, group: bool = False) -> "RunLimits":
        import time as _time

        from letta.settings import settings

        wall = _typed_int(settings.run_wall_clock_seconds)
        if wall is None and settings.run_wall_clock_seconds == 0:
            wall = None  # the operator explicitly disabled it
        return cls(run_started_monotonic=_time.monotonic(), wall_clock_seconds=wall, budget=budget, shared=group)


async def load_run_limits(agent, compaction_trigger: Optional[int] = None, run_id: Optional[str] = None) -> "RunLimits":
    """Load the agent's run limits at the start of a run.

    Reads the budget via :func:`create_token_budget`. When the operator's
    increase switch is on, an increase comes only from an
    agent_security_overrides row of kind 'budget_increase' written by the
    admin — the raised budget is that row's value, never agent metadata.
    Never raises: a failed provenance read fails closed (no increase).

    ``compaction_trigger`` floors the DEFAULT context-ratio limit at the
    loop's compaction trigger (v3 passes it; v1/v2, which have no
    compaction, do not).
    """
    from letta.llm_api.open_requests import THE_RUN
    from letta.llm_api.time_limit import THE_CALLERS_SECONDS
    from letta.settings import settings

    THE_RUN.set(run_id)
    # what the caller named for this turn (the state of the agent carries it)
    the_callers_seconds = getattr(getattr(agent, "agent_state", None), "_llm_timeout_seconds", None)

    # a group run shares one RunLimits across participants: the group
    # manager assigned it before the step; reuse it so the whole run is
    # bounded, not each participant turn
    existing = getattr(agent, "run_limits", None)
    if existing is not None and getattr(existing, "shared", False):
        agent.token_budget = existing.budget
        existing.set_the_end_for_the_model()
        return existing

    admin_increase: Optional[int] = None
    if settings.allow_agent_budget_increase:
        try:
            from letta.orm.app_security_managers import AgentSecurityOverrideManager

            row = await AgentSecurityOverrideManager().get(agent.agent_id, "budget_increase")
            if row is not None and row.set_by == "admin":
                value = (row.value or {}).get("token_budget_run")
                typed = _typed_int(value)
                if typed is not None:
                    admin_increase = typed
                    from letta.security.audit import AuditLogger

                    await AuditLogger().log(
                        agent_id=agent.agent_id,
                        organization_id=getattr(getattr(agent, "actor", None), "organization_id", None),
                        event_type="budget_increase_admin_override_used",
                        event_data={"token_budget_run": typed, "set_by": row.set_by},
                        actor_id=getattr(getattr(agent, "actor", None), "id", None),
                        principal_scope=agent.attribution.principal_scope,
                        principal_id=agent.attribution.principal_id,
                        idp_issuer=agent.attribution.idp_issuer,
                        idp_subject=agent.attribution.idp_subject,
                    )
        except Exception as e:
            if hasattr(agent, "logger"):
                agent.logger.warning(f"Failed to read the budget increase override; treating as absent: {e}")

    budget = create_token_budget(
        getattr(agent, "agent_state", None) or agent, admin_increase=admin_increase, compaction_trigger=compaction_trigger
    )
    limits = RunLimits.for_run(budget=budget)
    agent.run_limits = limits
    THE_CALLERS_SECONDS.set(the_callers_seconds)
    limits.set_the_end_for_the_model()
    return limits


def check_run_limits(limits: Optional[RunLimits], step_tokens: int = 0, total_run_tokens: int = 0, current_context_tokens: Optional[int] = None) -> Optional[str]:
    """Check tokens and the wall clock at the top of a step-loop
    iteration.

    Returns a tripped reason string when the run must stop, else None.
    The reason is stable and safe to log and audit; the caller sets
    ``StopReasonType.max_tokens_exceeded`` and records a security event
    naming the limit that tripped.
    """
    import time as _time

    if limits is None:
        return None
    if limits.tripped_reason:
        return limits.tripped_reason

    if limits.budget is not None and (step_tokens or total_run_tokens or current_context_tokens is not None):
        decision = limits.budget.check(
            step_tokens=step_tokens,
            total_run_tokens=total_run_tokens,
            current_context_tokens=current_context_tokens,
        )
        if decision.exceeded:
            limits.tripped_reason = f"budget:{decision.budget_type}:{decision.reason}"
            return limits.tripped_reason

    if limits.wall_clock_seconds is not None:
        elapsed = _time.monotonic() - limits.run_started_monotonic
        if elapsed > limits.wall_clock_seconds:
            limits.tripped_reason = f"wall_clock:run_wall_clock_seconds={limits.wall_clock_seconds} elapsed={elapsed:.1f}s"
            return limits.tripped_reason

    # loop detection stays a per-tool-call decision inside the policy
    # engine; the deployment default is merged at policy load, and the
    # operator's run-code carve-out is applied there (policy_gate.py).
    return None


def stop_reason_for_trip(trip):
    """Map a tripped-reason string to the client-visible stop reason.

    The trip string is stable and safe to log; the stop reason is the
    enumerated value clients see. A wall-clock trip gets its own value
    (``max_wall_clock_exceeded``); every other trip (the token and
    context budgets) keeps ``max_tokens_exceeded``.

    Returns ``letta.schemas.letta_stop_reason.StopReasonType``.
    """
    from letta.schemas.letta_stop_reason import StopReasonType

    if trip and trip.startswith("wall_clock:"):
        return StopReasonType.max_wall_clock_exceeded
    return StopReasonType.max_tokens_exceeded


# The machine-readable kinds recorded alongside a tripped limit (batch
# job metadata ``run_limit_kind``).
RUN_LIMIT_KIND_WALL_CLOCK = "wall_clock"
RUN_LIMIT_KIND_TOKEN_BUDGET = "token_budget"


async def audit_run_limit_trip(agent, detail: str) -> None:
    """Record a security event naming which run limit tripped, so
    operators can see a stopped run without reading logs."""
    try:
        from letta.security.audit import AuditLogger

        await AuditLogger().log(
            agent_id=getattr(agent, "agent_id", None),
            organization_id=getattr(getattr(agent, "actor", None), "organization_id", None),
            event_type="run_limit_tripped",
            event_data={"detail": detail},
            actor_id=getattr(getattr(agent, "actor", None), "id", None),
            principal_scope=agent.attribution.principal_scope,
            principal_id=agent.attribution.principal_id,
            idp_issuer=agent.attribution.idp_issuer,
            idp_subject=agent.attribution.idp_subject,
        )
    except Exception:
        if hasattr(agent, "logger"):
            agent.logger.warning("run limit audit write failed")


async def the_runs_limit_behind(agent, an_error: BaseException) -> Optional[str]:
    """The stop reason if the step failed because the run's time was over, with its event. Otherwise None."""
    from letta.llm_api.time_limit import is_the_runs_limit
    from letta.schemas.letta_stop_reason import StopReasonType

    if not is_the_runs_limit(an_error):
        return None
    limits = getattr(agent, "run_limits", None)
    await audit_run_limit_trip(agent, f"wall_clock:run_wall_clock_seconds={getattr(limits, 'wall_clock_seconds', None)} during a model request")
    return StopReasonType.max_wall_clock_exceeded.value


# ---------------------------------------------------------------------------
# Circuit breaker — called per error
# ---------------------------------------------------------------------------


def handle_circuit_breaker_error(agent, error_type: str) -> Optional[str]:
    """Record an error with the circuit breaker and return the recovery action.

    Wraps ``agent.circuit_breaker.record_error()`` so that agent
    subclasses call this one-liner instead of interacting with the
    circuit breaker directly. Keeps the HIGH-activity agent file
    diffs minimal.

    Returns:
        ``"auto_compact"`` if the threshold is exceeded, ``None`` otherwise.
    """
    return agent.circuit_breaker.record_error(error_type)
# v0.16.37: replacement for blocked tool-call arguments at the
# storage redaction point. MUST be a valid JSON object STRING: the persisted
# tool_use message is replayed to the provider on the next request, and
# providers reject non-JSON arguments (rig catch: Ollama 400
# "invalid tool call arguments" killed the turn after a blocked call).
BLOCKED_ARGS_REDACTION_MARKER = '{"redacted": "Tool call arguments withheld by security policy."}'


