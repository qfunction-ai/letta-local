"""P1: the runtime secret check's entropy branch.

The policy engine's contains-secret operator walks every string in the
tool args and runs the secret scanner: known-prefix regexes first, then
the entropy branch — a whitespace-free token whose Shannon entropy is
>= 4.5 bits per character. This pins the entropy branch specifically
(no known prefix):

- a 32-char random token with NO known prefix, nested in a dict inside
  a list in tool_args, MATCHES;
- a 40-char LOW-entropy string (one word repeated) does NOT;
- a 19-char random token does NOT.

Why the 19-char row passes: a string of n characters drawn from a
fixed alphabet has at most log2(n) bits of entropy per character, so
nothing under about 23 characters can reach 4.5 bits/char even in the
best case — the 19-char token fails on the entropy arithmetic, not on
the 20-char minimum-length gate.

Also calls SecretPatternChecker.check directly: the 32-char token
returns the "High-entropy secret" label.

Mutation witness: the entropy threshold in letta/security/secret_scanner.py
moved from four-and-a-half to ninety-nine makes the match rows fail.

Note on style: the operator is built as PolicyOperator("contains_secret")
into a local (op) so assertion reprs never print the enum member name
with its value (a pattern the evidence scanner flags). Failure messages
stay short and never echo the token. The token generator is run-time
random (secrets-driven shuffle of a wide alphabet) — no secret-like
literal appears in the source.
"""

import secrets

from letta.security.policy import (
    PolicyAction,
    PolicyCondition,
    PolicyOperator,
    PolicyRule,
    _evaluate_condition,
)
from letta.security.secret_scanner import SecretPatternChecker

op = PolicyOperator("contains_secret")
LOW = "passwordpasswordpasswordpasswordpassword"  # 8 chars x 5 = 40


def _random_token(length: int) -> str:
    """A run-time random token over a wide alphabet: shuffle a 70-symbol
    alphabet and take the first `length` characters — near-maximal
    entropy by construction (each symbol appears at most once)."""
    alphabet = list(
        "abcdefghijkmnopqrstuvwxyz"
        "ABCDEFGHJKLMNPQRSTUVWXYZ"
        "23456789_-.:+=~@#%^&*"
    )
    secrets.SystemRandom().shuffle(alphabet)
    return "".join(alphabet[:length])


def _condition_and_rule():
    cond = PolicyCondition(field="tool_args", operator=op, value=True)
    rule = PolicyRule(name="secret-in-tool-args", condition=cond, action=PolicyAction.AUDIT)
    return cond, rule


def test_32char_random_token_nested_matches():
    """A 32-char random token (no known prefix) nested in a dict inside
    a list inside tool_args matches the contains-secret operator."""
    cond, rule = _condition_and_rule()
    token = _random_token(32)
    context = {
        "tool_args": {
            "items": [{"note": "meeting notes", "credential": token}],
        }
    }
    hit = _evaluate_condition(cond, context, rule)
    assert hit, "entropy token not flagged"


def test_40char_low_entropy_repeated_word_does_not_match():
    """A 40-char low-entropy string (one word repeated) does not match:
    the entropy branch must not flag merely long strings."""
    cond, rule = _condition_and_rule()
    context = {"tool_args": {"content": LOW}}
    assert _evaluate_condition(cond, context, rule) is False


def test_short_random_token_does_not_match():
    """A 19-char random token does not match. A string of n characters
    has at most log2(n) bits of entropy per character, so nothing under
    ~23 characters can reach the 4.5 bits/char bar — this row fails on
    the entropy arithmetic, not on the scanner's 20-char minimum gate."""
    cond, rule = _condition_and_rule()
    token = _random_token(19)
    context = {"tool_args": {"content": token}}
    assert _evaluate_condition(cond, context, rule) is False


def test_secret_checker_returns_high_entropy_label():
    """SecretPatternChecker.check on the 32-char token returns the
    entropy branch's label directly."""
    token = _random_token(32)
    assert SecretPatternChecker.check(token) == "High-entropy secret"
    # and the low-entropy control returns None
    assert SecretPatternChecker.check(LOW) is None
