"""The server-side step ceiling.

A requested step count is clamped at every agent step-loop entry, before
the loop, so the range and everything derived from it (is_final_step,
remaining_turns) use the clamped value:

- None or a value below 1 -> the default step count, or the ceiling if it
  is lower (min(DEFAULT_MAX_STEPS, ceiling)): a request without a step
  count never runs past the operator's ceiling;
- a value above the ceiling (settings.max_steps_ceiling) -> the ceiling,
  with one INFO log per call naming the requested and the applied value;
- otherwise unchanged.

The ceiling bounds a single agent step loop. Group max_turns loops are a
separate knob and are not clamped by this (each turn's agent step is).
"""

from letta.constants import DEFAULT_MAX_STEPS


def clamp_max_steps(requested) -> int:
    from letta.log import get_logger
    from letta.settings import settings

    logger = get_logger(__name__)
    ceiling = max(int(settings.max_steps_ceiling), 1)
    if requested is None or requested < 1:
        return min(DEFAULT_MAX_STEPS, ceiling)
    if requested > ceiling:
        logger.info(
            "max_steps requested (%d) exceeds the server ceiling; running %d steps instead",
            requested,
            ceiling,
        )
        return ceiling
    return requested
