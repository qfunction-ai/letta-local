"""Evaluate one direct tool call against the agent's tool-call policy.

Execution paths that invoke an agent's tools outside the interactive
loop — the per-agent tool run endpoint and the batch resume worker —
must apply the agent's tool-call policy the way the loop does. This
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

Per-run call counts and loop windows apply within agent runs only;
these one-shot paths do not carry that state.

Outcome is one of ``allow``, ``deny`` or ``approval``. On anything but
``allow`` the caller must not execute the tool; for ``deny`` the
standard TOOL_DENIED audit event is already recorded here (matching the
loop's denial path).
"""

from __future__ import annotations

import json
from typing import Any, Optional, Tuple

DENY_MESSAGE = "Tool '{name}' was denied by the security policy."
APPROVAL_MESSAGE = "Tool '{name}' requires approval and must run through the agent."
SANDBOX_NO_INJECTION_MESSAGE = (
    "run_code runs without tool injection for this agent because its tool policy restricts tool calls."
)


async def evaluate_direct_tool_call(
    agent_state,
    actor,
    tool,
    tool_name: str,
    args: Optional[dict],
    direct_attribution=None,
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
        actor's organization), the agent's opt-in argument-validation
        flag, and a canary checker for the loader to arm, so the checks
        behave as they do in the loop.
        """

        def __init__(self):
            from letta.security.canary import CanaryChecker
            from letta.settings import settings as _settings

            self.agent_id = agent_state.id
            self.actor = actor
            self.policy_checker = PolicyChecker()
            self.audit_logger = AuditLogger()
            self.attribution = direct_attribution
            self.logger = get_logger(__name__)
            self.agent_state = agent_state
            # v0.16.44: the constructor carries the deployment default; the
            # async resolution below refines it with the
            # admin-provenance validation_off override
            self.tool_arg_validation_enabled = _settings.content_validation_default
            self.tool_output_validation_enabled = _settings.content_validation_default
            self.arg_validation_mode = _settings.arg_validation_mode
            self.canary_checker = CanaryChecker()

    shim = _PolicyAgentShim()
    try:
        await _sec.load_tool_call_policy(shim)
    except Exception:
        shim.policy_checker.deny_all = True
    # v0.16.44: the same resolution the loop uses — deployment default
    # plus the admin-provenance validation_off override
    shim.tool_arg_validation_enabled = await _sec.content_validation_enabled(agent_state)
    shim.tool_output_validation_enabled = shim.tool_arg_validation_enabled

    # Load the canary the way the loop does (fail-closed on error: a
    # fresh armed value still catches exfiltration).
    from letta.security.canary import CanaryChecker

    try:
        await _sec.load_canary(shim)
    except Exception:
        if not shim.canary_checker.canary_value:
            shim.canary_checker.update_canary(CanaryChecker.generate_canary_value())
    canary_checker = shim.canary_checker

    tool_schema = tool.json_schema if getattr(tool, "json_schema", None) else None
    canonical_args = canonicalize_tool_args(dict(args or {}), tool_schema)

    # The canary check runs FIRST, before any approval or denial
    # handling (a canary-bearing call must never reach a human approval
    # request) — same order as the loop, with the same audit event.
    if canary_checker.check(canonical_args) or canary_checker.check_text(json.dumps(dict(args or {}))):
        from letta.security.audit_helpers import log_canary_detected

        await log_canary_detected(shim.audit_logger, shim.agent_id, actor, tool_name, None, None, attribution=shim.attribution)
        reason = f"Tool '{tool_name}' was denied by the security policy."
        return "deny", reason, canonical_args

    # requires_approval tool rules gate exactly like a policy
    # require_approval match (the loop treats those tools as needing
    # approval; batch has no approval flow). The refusal is audited the
    # same way as a denial, with the approval reason.
    for tool_rule in getattr(agent_state, "tool_rules", None) or []:
        if getattr(tool_rule, "type", None) == "requires_approval" and getattr(tool_rule, "tool_name", None) in (None, tool_name):
            reason = APPROVAL_MESSAGE.format(name=tool_name)
            from letta.security.audit_helpers import log_tool_denied

            await log_tool_denied(shim.audit_logger, shim.agent_id, actor, tool_name, reason, None, None, matched_rule="requires_approval_tool_rule", attribution=shim.attribution)
            return "approval", reason, canonical_args

    decision = await _sec.check_policy(shim, tool_name, canonical_args, None, None)
    if not decision.allowed:
        from letta.security.audit_helpers import log_tool_denied

        if decision.action == "require_approval":
            reason = APPROVAL_MESSAGE.format(name=tool_name)
            await log_tool_denied(shim.audit_logger, shim.agent_id, actor, tool_name, reason, None, None, matched_rule=decision.matched_rule, attribution=shim.attribution)
        else:
            reason = DENY_MESSAGE.format(name=tool_name)
            await log_tool_denied(
                shim.audit_logger, shim.agent_id, actor, tool_name, decision.reason, None, None, matched_rule=decision.matched_rule,
                attribution=shim.attribution,
            )
        return "deny" if decision.action != "require_approval" else "approval", reason, canonical_args

    return "allow", None, canonical_args


async def load_policy_for_state(agent_state, actor) -> Any:
    """Load the agent's policy into a fresh checker for the sandbox
    path (run_code_with_tools).

    Same fail-closed loader as the loop, scoped to the requesting
    actor's organization. On load failure the checker is left in the
    deny-all state — the loader handles the failure internally, so this
    call does not raise for a failed load.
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
