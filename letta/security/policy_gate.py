"""Decide whether an agent's tool-call policy restricts tool calls.

A restrictive policy cannot be honored by execution paths that do not
evaluate the policy per call (today: sandboxed code execution that can
invoke the agent's other tools without a per-call policy check). Such
paths must refuse up front when the policy is restrictive, and must
also refuse when the policy cannot be loaded (fail-closed).

This is the single place that defines "restrictive" — callers must not
duplicate the rule logic. Accepts either the checker (its ``policy``
and ``deny_all`` are read) or a bare policy (fail-closed state unknown,
treated as not deny-all).
"""

from __future__ import annotations

from typing import Any, Optional

RESTRICTIVE_MESSAGE = "run_code_with_tools is disabled for this agent because its tool policy restricts tool calls."


def policy_is_restrictive(
    policy_or_checker: Optional[Any],
    tool_rules: Optional[list] = None,
    ignore_default_loop_detection: bool = False,
    arg_validation_mode: Optional[str] = None,
) -> bool:
    """True when the policy would deny, gate, or rate-limit any tool call.

    ``policy_or_checker`` may be a :class:`PolicyChecker` (the
    fail-closed ``deny_all`` flag is honored) or a bare
    :class:`ToolCallPolicy`. ``None`` is fail-closed and restrictive.

    Restrictive means any of:
      - the checker is in the fail-closed deny-all state;
      - ``denied_tools`` is non-empty;
      - ``approval_required_tools`` is non-empty;
      - ``max_calls_per_tool`` is non-empty;
      - loop detection is enabled;
      - ``defaults.action`` is not allow;
      - ``defaults.max_tool_calls`` is set;
      - any rule's action is deny or require_approval;
      - any of the agent's tool rules requires approval.

    Audit-only and allow rules — including the injected default
    secret-audit rule — are not restrictive.
    """
    from letta.security.policy import PolicyAction, ToolCallPolicy

    # Fail-closed: a policy that could not be loaded is maximally
    # restrictive.
    if policy_or_checker is None:
        return True

    if isinstance(policy_or_checker, ToolCallPolicy):
        policy = policy_or_checker
    else:
        # Anything checker-shaped: honor its deny_all flag and read its
        # policy. A checker without a usable policy is fail-closed.
        policy = getattr(policy_or_checker, "policy", None)
        if getattr(policy_or_checker, "deny_all", False):
            return True

    if policy is None:
        return True

    if policy.denied_tools:
        return True
    if policy.approval_required_tools:
        return True
    # Argument validation in deny mode refuses tool calls: the inline
    # custom-tool source would bypass the per-call validator, so a
    # deny-mode agent cannot run the sandbox at all. The same effective
    # mode resolution as the validator itself: the agent's own mode wins
    # over the deployment default.
    from letta.settings import settings as _settings

    effective_arg_mode = arg_validation_mode or getattr(_settings, "arg_validation_mode", None)
    if effective_arg_mode == "deny":
        return True
    if policy.max_calls_per_tool:
        return True
    if policy.loop_detection is not None and policy.loop_detection.enabled:
        # Loop detection that came from the deployment default (not an
        # admin-stored policy) does not gate the sandbox when the
        # operator opted in via LETTA_ALLOW_RUN_CODE_WITH_TOOLS. An
        # admin-stored loop detection still gates.
        default_only = getattr(policy, "loop_detection_is_default", False)
        if default_only and ignore_default_loop_detection:
            pass  # the deployment default does not count for this caller
        else:
            if default_only:
                from letta.settings import settings

                if settings.allow_run_code_with_tools:
                    return False
            return True

    defaults = policy.defaults
    if defaults is not None:
        if defaults.action != PolicyAction.ALLOW:
            return True
        if defaults.max_tool_calls is not None:
            return True

    for rule in policy.rules:
        if rule.action in (PolicyAction.DENY, PolicyAction.REQUIRE_APPROVAL):
            return True

    for tool_rule in tool_rules or []:
        if getattr(tool_rule, "type", None) == "requires_approval":
            return True

    return False
