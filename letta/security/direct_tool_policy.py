"""Evaluate one direct tool call against the agent's tool-call policy.

Execution paths that invoke an agent's tools outside the interactive
loop — the per-agent tool run endpoint and the batch resume worker —
must apply the agent's tool-call policy exactly as the loop does. This
helper is the one shared implementation:

  - the policy loads through the same fail-closed loader the loop uses
    (``load_tool_call_policy``, scoped to the actor's organization);
  - arguments are canonicalized with the same ``canonicalize_tool_args``
    (the tool's schema in hand);
  - the call is evaluated through the same ``check_policy`` so the audit
    trail matches the loop's;
  - a tool carrying a ``requires_approval`` tool rule is treated exactly
    like a policy ``require_approval`` match — the loop gates those
    tools on approval, and so do these paths;
  - optional tool-argument validation (agent metadata
    ``enable_content_validation``) runs on the same terms as the loop.

Outcome is one of ``allow``, ``deny`` or ``approval``. On anything but
``allow`` the caller must not execute the tool; for ``deny`` the
standard TOOL_DENIED audit event is already recorded here (matching the
loop's denial path).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

DENY_MESSAGE = "Tool '{name}' was denied by the security policy."
APPROVAL_MESSAGE = "Tool '{name}' requires approval and must run through the agent."


def _arg_validation_enabled(agent_state) -> bool:
    """Read the opt-in flag from agent metadata, exactly as init_security does."""
    metadata = getattr(agent_state, "metadata", {}) or {}
    return bool(metadata.get("enable_content_validation", False))


async def evaluate_direct_tool_call(
    agent_state,
    actor,
    tool,
    tool_name: str,
    args: Optional[dict],
) -> Tuple[str, Optional[str], dict]:
    """Check one direct tool call against the agent's tool-call policy.

    Args:
        agent_state: the agent whose policy applies (its ``tool_rules``
            and ``metadata`` are honored).
        actor: the requesting user (scopes the policy load to the
            actor's organization).
        tool: the target tool object (its ``json_schema`` feeds
            argument canonicalization and validation); may be None.
        tool_name: the tool's name.
        args: the raw arguments to canonicalize.

    Returns:
        ``(outcome, reason, canonical_args)`` — outcome ``allow`` with
        reason None when the call may proceed (execute
        ``canonical_args``); ``deny`` or ``approval`` with a
        human-readable reason otherwise. On ``deny`` the TOOL_DENIED
        audit event is recorded before returning.
    """
    from letta.security import agent_security as _sec
    from letta.security.arg_canonicalizer import canonicalize_tool_args
    from letta.security.audit import AuditLogger
    from letta.security.policy import PolicyChecker

    class _PolicyAgentShim:
        """Minimal agent view for the shared security helpers.

        Carries the requesting actor (the policy load is scoped to the
        actor's organization) and the agent's opt-in argument-validation
        flag, so the check behaves as it does in the loop.
        """

        def __init__(self):
            self.agent_id = agent_state.id
            self.actor = actor
            self.policy_checker = PolicyChecker()
            self.audit_logger = AuditLogger()
            self.logger = get_logger(__name__)
            self.agent_state = agent_state
            self.tool_arg_validation_enabled = _arg_validation_enabled(agent_state)

    shim = _PolicyAgentShim()
    try:
        await _sec.load_tool_call_policy(shim)
    except Exception:
        shim.policy_checker.deny_all = True

    tool_schema = tool.json_schema if getattr(tool, "json_schema", None) else None
    canonical_args = canonicalize_tool_args(dict(args or {}), tool_schema)

    # requires_approval tool rules gate exactly like a policy
    # require_approval match (the loop treats those tools as needing
    # approval; batch has no approval flow).
    for tool_rule in getattr(agent_state, "tool_rules", None) or []:
        if getattr(tool_rule, "type", None) == "requires_approval" and getattr(tool_rule, "tool_name", None) in (None, tool_name):
            reason = APPROVAL_MESSAGE.format(name=tool_name)
            return "approval", reason, canonical_args

    decision = await _sec.check_policy(shim, tool_name, canonical_args, None, None)
    if not decision.allowed:
        if decision.action == "require_approval":
            reason = APPROVAL_MESSAGE.format(name=tool_name)
        else:
            reason = DENY_MESSAGE.format(name=tool_name)
            from letta.security.audit_helpers import log_tool_denied

            await log_tool_denied(
                shim.audit_logger, shim.agent_id, actor, tool_name, decision.reason, None, None, matched_rule=decision.matched_rule
            )
        return "deny" if decision.action != "require_approval" else "approval", reason, canonical_args

    return "allow", None, canonical_args


async def load_policy_for_state(agent_state, actor) -> Any:
    """Load the agent's policy into a fresh checker for the sandbox
    path (run_code_with_tools).

    Same fail-closed loader as the loop, scoped to the requesting
    actor's organization. Raises on load failure — callers decide their
    own fail-closed posture (run_code_with_tools treats any failure as
    deny-all via ``policy_is_restrictive`` seeing the raised path as a
    fresh deny-all checker).
    """
    from letta.security.agent_security import load_tool_call_policy
    from letta.security.policy import PolicyChecker

    class _PolicyShim:
        """Minimal policy-bearing view of an agent for the loader."""

        def __init__(self):
            self.agent_id = agent_state.id
            self.actor = actor
            self.policy_checker = PolicyChecker()
            self.logger = get_logger(__name__)

    shim = _PolicyShim()
    await load_tool_call_policy(shim)
    return shim.policy_checker


def get_logger(name: str):
    from letta.log import get_logger as _get

    return _get(name)
