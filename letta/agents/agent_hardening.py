"""Agent hardening — circuit breaker and token budget lifecycle.

Owns all circuit breaker and token budget state management so that
HIGH-activity shared agent files (V2, V3) don't store fork-local
state or methods. The agent files import this module and call its
functions via delegation — one import line, zero fork-local methods.

The circuit breaker is lazy-created and cached on the agent object
via a private attribute. The token budget is a pure function that
reads from agent_state.metadata — no self needed.

This module exists because base_agent_v2.py has 14 upstream commits
(MODERATE activity). Adding fork-local state or methods to it creates
merge conflicts on every upstream change. The right pattern is: fork
logic in a new module, shared file gets one import line.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from letta.agents.base_agent_v2 import BaseAgentV2
    from letta.agents.circuit_breaker import AgentCircuitBreaker
    from letta.agents.token_budget import TokenBudget

# Private attribute names for caching on the agent object.
# Prefixed with underscore to signal "internal, don't touch".
_CB_ATTR = "_circuit_breaker"
_TB_ATTR = "_token_budget"


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------


def get_circuit_breaker(agent: "BaseAgentV2") -> "AgentCircuitBreaker":
    """Lazy-create and cache the circuit breaker on the agent.

    The circuit breaker is stateless across runs (reset at start of each
    run), so caching it is safe. It's created once per agent process.
    """
    cb = getattr(agent, _CB_ATTR, None)
    if cb is None:
        from letta.agents.circuit_breaker import AgentCircuitBreaker

        cb = AgentCircuitBreaker()
        setattr(agent, _CB_ATTR, cb)
    return cb


def reset_circuit_breaker(agent: "BaseAgentV2") -> None:
    """Reset circuit breaker at the start of a new run."""
    get_circuit_breaker(agent).reset()


def record_circuit_breaker_error(agent: "BaseAgentV2", error_type: str) -> Optional[str]:
    """Record an error and return the recovery action if threshold exceeded.

    Returns "auto_compact" if the consecutive error threshold for this
    error type is exceeded, None otherwise.
    """
    return get_circuit_breaker(agent).record_error(error_type)


def record_circuit_breaker_success(agent: "BaseAgentV2") -> None:
    """Reset all circuit breaker counters on a successful step.

    A single success breaks the death spiral.
    """
    get_circuit_breaker(agent).record_success()


def get_circuit_breaker_counts(agent: "BaseAgentV2") -> dict[str, int]:
    """Return the current consecutive error counts per category."""
    return get_circuit_breaker(agent).get_counts()


# ---------------------------------------------------------------------------
# Token budget
# ---------------------------------------------------------------------------


def create_token_budget(agent_state) -> "TokenBudget":
    """Deprecated alias for the one resolver in
    ``letta.security.agent_security``; kept so older imports keep
    working. New code imports from agent_security directly."""
    from letta.security.agent_security import create_token_budget as _resolve

    return _resolve(agent_state)


# ---------------------------------------------------------------------------
# Combined initialization
# ---------------------------------------------------------------------------


def init_run_hardening(agent: "BaseAgentV2") -> None:
    """Initialize token budget and reset circuit breaker for a new run.

    Call this once at the start of each step()/stream() entry point.
    Replaces two lines:
        self.token_budget = self._create_token_budget(self.agent_state)
        self.circuit_breaker.reset()
    with one:
        _ah.init_run_hardening(self)
    """
    from letta.security.agent_security import create_token_budget as _resolve

    agent.token_budget = _resolve(agent.agent_state)
    reset_circuit_breaker(agent)
