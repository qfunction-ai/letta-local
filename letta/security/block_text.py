"""Block-text escaping and label hygiene for memory blocks.

Render-time escaping: block values, descriptions and metadata reached
the system prompt raw, so a value could close its own ``</value>`` tag,
forge a ``read_only=true`` metadata line, or open a new block. The
helpers here are applied at every renderer write site, unconditionally
(the tool-result labelling setting does not gate them), and inverted by
``decode_block_text`` inside the memory tools so the model works in the
form it sees ("copy what you see").

Decode order is the exact inverse of escape order: ``&lt;`` then
``&gt;`` then ``&amp;`` last, so ``decode(escape(s)) == s`` for every
string and a stored literal entity (e.g. ``&lt;``) displays as
``&amp;lt;`` and copies back byte-exact.
"""

from __future__ import annotations

import re

# The escape alphabet: the three markup-significant characters.
_ESCAPES = (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"))
# the decode is the exact inverse of the escapes: the ampersand entity
# is decoded LAST, so decoding is one level and never cascades
_DECODE_ORDER = (("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&amp;", "&"))

# Label charset: git memory uses slash-separated namespaces
# (system/human, skills/<name>), so "/" is allowed; "." is allowed for
# dot-names. Everything else is refused on create, update and rename.
_LABEL_ALLOWED_RE = re.compile(r"^[A-Za-z0-9_./-]+$")

# Tag-name charset for rendered markup. "/" is never allowed inside a
# tag name: the standard renderers strip it (documented), the git
# renderer splits on it and cleans each segment separately.
_TAG_ALLOWED_RE = re.compile(r"[^A-Za-z0-9_.-]")

# Structural element names the renderers emit themselves. A label that
# equals one of these (or a "/"-segment of one) would collide with the
# renderer's own markup, so it is refused on create, update and rename.
RESERVED_TAG_NAMES = frozenset(
    {
        "memory_blocks",
        "value",
        "description",
        "metadata",
        "warning",
        "self",
        "memory",
        "external",
        "projection",
        "external_projection",
        "available_skills",
        "skill",
    }
)

# The sections of the default system prompt. A model reads <Action_Rules>
# as it reads <action_rules>, so these are refused in every case.
PROMPT_SECTION_NAMES = frozenset(
    {
        "base_instructions",
        "instructions_and_data",
        "evidence_rules",
        "action_rules",
        "sensitive_data_rules",
        "memory",
    }
)


def escape_block_text(text: str | None) -> str:
    """Escape the markup-significant characters in block text.

    Applied at render time to values, descriptions, skills
    descriptions, persona text and metadata-adjacent content, and to
    every tool-return echo of block text.
    """
    s = text if text is not None else ""
    for raw, esc in _ESCAPES:
        s = s.replace(raw, esc)
    # the double quote ends an attribute value: a label like x" could
    # close the name="…" attribute of the file or directory tag
    s = s.replace('"', "&quot;")
    return s


def decode_block_text(text: str | None) -> str:
    """Decode exactly the three entities ``escape_block_text`` emits.

    Order matters: the ampersand entity is decoded LAST so decoding is
    the exact inverse of escaping (one level, no cascades).
    """
    s = text if text is not None else ""
    for esc, raw in _DECODE_ORDER:
        s = s.replace(esc, raw)
    return s


def validate_block_label(label: str) -> str:
    """Validate a block label on create, update and rename.

    Refuses anything outside ``[A-Za-z0-9_/.-]`` (entity-escaping a tag
    name cannot stop forgery: a label like ``human read_only=true``
    needs none of ``<>&``) and refuses reserved structural names, on
    the whole label, on each "/"-segment, and on the tag that is left
    when the flat renderers remove the "/" (``mem/ory``).

    Returns the label unchanged when valid; raises ValueError otherwise.
    """
    label = label or ""
    if not label:
        raise ValueError("Block label cannot be empty.")
    if not _LABEL_ALLOWED_RE.fullmatch(label):
        raise ValueError(
            f"Invalid block label '{label}': labels may only contain letters, digits, '_', '.', '/' and '-'."
        )
    for segment in [*label.split("/"), sanitise_tag_name(label)]:
        if segment in RESERVED_TAG_NAMES or segment.lower() in PROMPT_SECTION_NAMES:
            raise ValueError(
                f"Invalid block label '{label}': '{segment}' is a reserved structural name and cannot be used."
            )
    return label


def sanitise_tag_name(label: str | None) -> str:
    """Build a markup-safe tag name from a label for the flat renderers.

    Every character outside ``[A-Za-z0-9_.-]`` is removed — including
    ``/``, which the standard renderers do not allow inside a tag name
    (a git label ``system/human`` therefore shows as ``systemhuman``
    there; git-enabled agents render through the git renderer, which
    keeps the path by cleaning each segment separately). A legacy label
    like ``human read_only=true`` sanitises to ``humanreadonlytrue``:
    the injected text is stripped, not emitted, so no forgery survives.
    """
    s = label or ""
    return _TAG_ALLOWED_RE.sub("", s)


def sanitise_tag_segments(label: str | None, strip_prefix: str | None = None) -> list[str]:
    """Build markup-safe path segments from a label for the git renderer.

    The label is split on "/" (optionally after removing a namespace
    prefix such as ``system/``), and each segment is cleaned separately,
    so ``system/human`` keeps its path structure instead of collapsing.
    """
    s = label or ""
    if strip_prefix and s.startswith(strip_prefix):
        s = s.removeprefix(strip_prefix)
    segments = []
    for part in s.split("/"):
        if not part:
            continue
        cleaned = _TAG_ALLOWED_RE.sub("", part)
        if cleaned:
            segments.append(cleaned)
    return segments


def assert_no_tag_collision(new_label: str, other_labels) -> None:
    """Refuse a label whose sanitised tag name collides with another
    label on the same agent.

    Two labels that clean to the same tag name would render as the same
    element (or as a suffixed variant), so the second one is refused on
    create, update and rename. Legacy collisions that already exist
    render with a deterministic suffix instead (the renderer tracks the
    tag names it has emitted within one render).
    """
    new_tag = sanitise_tag_name(new_label)
    for other in other_labels:
        if other == new_label:
            continue
        if sanitise_tag_name(other) == new_tag:
            raise ValueError(
                f"Invalid block label '{new_label}': it renders as the same tag as existing label '{other}'."
            )


# The memory tools whose arguments carry block text. Their string
# arguments are decoded BEFORE the content-validator injection patterns
# run, so an argument of "&lt;&lt;SYS&gt;&gt;" is seen (and refused) as
# "<<SYS>>" instead of passing the check in escaped form.
MEMORY_TOOL_NAMES = frozenset(
    {
        "core_memory_append",
        "core_memory_replace",
        "memory_replace",
        "memory_insert",
        "memory_apply_patch",
        "memory_str_replace",
        "memory_str_insert",
        "memory_rethink",
        "memory_finish_edits",
        "memory_update_description",
        "memory_rename",
        "memory_delete",
        "memory",
        "memory_create",
        "rethink_memory",
    }
)


def decode_memory_tool_args(tool_name: str, tool_args: dict) -> dict:
    """Return the tool args with block-text arguments decoded for
    memory tools; other tools are returned unchanged."""
    if tool_name not in MEMORY_TOOL_NAMES or not tool_args:
        return tool_args
    decoded = dict(tool_args)
    for key, value in decoded.items():
        if isinstance(value, str):
            decoded[key] = decode_block_text(value)
    return decoded
