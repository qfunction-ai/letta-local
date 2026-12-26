"""Invisible characters at ingest and at the model boundary.

`normalize_untrusted_text(s) -> (normalized, report)` removes hidden and
spoofable characters from text that enters the model context or the
persistence layer, script-aware: characters that legitimate scripts use
are kept (and reported), everything else in their class is removed. The
raw upload is never touched — only the indexed, stored and served text
is normalized.

Classes:
  always removed:      tag block (except valid RGI subdivision flags),
                       bidi overrides, annotation/music markers, the
                       Hangul fillers, the Mongolian vowel separator
  adjacency-kept:      ZWNJ/ZWJ, variation selectors, bidi isolates and
                       marks, soft hyphen, combining grapheme joiner
  removed when isolated: U+200B, U+2060–U+2064, U+FEFF (a leading BOM
                       in a file ingest is always dropped)

The Unicode reference data is vendored under `letta/security/data/unicode/`
(UTS #51 emoji sequences, UCD emoji variation sequences, the IVD
registry) and loaded at import. Nothing here performs network I/O.
"""

from __future__ import annotations

import asyncio
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

import regex as _regex

_DATA_DIR = Path(__file__).parent / "data" / "unicode"

# ─── code-point classes ──────────────────────────────────────────────

_TAG_RANGE = (0xE0020, 0xE007F)
_TAG_BASE = 0xE0000  # tag chars are U+E00XX for ASCII XX
_SCALAR_TAG_END = 0xE007F
_VS_EMOJI_RANGE = (0xFE00, 0xFE0F)
_VS_IDEO_RANGE = (0xE0100, 0xE01EF)

_BIDI_OVERRIDES = frozenset(range(0x202A, 0x202F))  # LRE RLE PDF LRO RLO
_INTERLINEAR = frozenset(range(0xFFF9, 0xFFFC))  # interlinear annotation
_MUSIC_ANNOTATION = frozenset(range(0x1D173, 0x1D17B))
_HANGUL_FILLERS = frozenset({0x115F, 0x1160, 0x3164, 0xFFA0})
_MONGOLIAN_VOWEL_SEPARATOR = frozenset({0x180E})
_ISOLATED = frozenset({0x200B, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064, 0xFEFF})
_ZWNJ = 0x200C
_ZWJ = 0x200D
_SOFT_HYPHEN = 0x00AD
_CGF = 0x034F  # combining grapheme joiner
_BIDI_MARKS = frozenset({0x200E, 0x200F, 0x061C})
_BIDI_ISOLATE_INITIATORS = frozenset({0x2066, 0x2067, 0x2068})
_BIDI_ISOLATE_POP = 0x2069

_EXT_PICTOGRAPHIC = _regex.compile(r"\p{Extended_Pictographic}")

# the scripts that legitimately use ZWNJ/ZWJ (cursive joining and
# conjunct control)
_SCRIPTS_USING_JOINERS = frozenset(
    {
        "Arabic",
        "Devanagari",
        "Bengali",
        "Gurmukhi",
        "Gujarati",
        "Oriya",
        "Tamil",
        "Telugu",
        "Kannada",
        "Malayalam",
        "Sinhala",
        "Khmer",
        "Tai_Tham",
        "Hebrew",
    }
)
# the alphabetic scripts that legitimately use the soft hyphen
_SOFT_HYPHEN_SCRIPTS = frozenset({"Latin", "Greek", "Cyrillic", "Arabic", "Hebrew"})


_SCRIPT_LOOKUPS = {name: _regex.compile(rf"\p{{Script={name}}}") for name in (_SCRIPTS_USING_JOINERS | _SOFT_HYPHEN_SCRIPTS)}


def _script_of(ch: str) -> str:
    """The script NAME of one character, but only for the scripts this
    module cares about ('' otherwise) — the adjacency decisions only
    ever compare against the allow-sets."""
    for name, pattern in _SCRIPT_LOOKUPS.items():
        if pattern.match(ch):
            return name
    return ""


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M")


def _is_ext_pictographic(ch: str) -> bool:
    return _EXT_PICTOGRAPHIC.match(ch) is not None and not _is_letter(ch)


def _is_rtl_letter(ch: str) -> bool:
    return unicodedata.bidirectional(ch) in ("R", "AL")


# ─── vendored data ───────────────────────────────────────────────────


def _load_rgi_subdivision_flags() -> frozenset:
    """The RGI subdivision-flag tag sequences from the vendored UTS #51
    emoji-sequences.txt: each flag is 1F3F4 + tag chars + E007F; the set
    stores the tag-char code points BETWEEN the base and the terminator
    (2–6 of them)."""
    flags: set = set()
    path = _DATA_DIR / "emoji-sequences.txt"
    for line in path.read_text(encoding="utf-8").splitlines():
        if "RGI_Emoji_Tag_Sequence" not in line or line.lstrip().startswith("#"):
            continue
        head = line.split("#", 1)[0]
        parts = [p.strip() for p in head.split(";")]
        if len(parts) < 2:
            continue
        sequence = [int(cp, 16) for cp in parts[0].split()]
        # a subdivision flag: 1F3F4 + 2..6 tag chars + E007F
        if len(sequence) >= 3 and sequence[0] == 0x1F3F4 and sequence[-1] == _SCALAR_TAG_END:
            tags = tuple(sequence[1:-1])
            if 2 <= len(tags) <= 6 and all(_TAG_BASE <= t <= _TAG_RANGE[1] for t in tags):
                flags.add(tags)
    return frozenset(flags)


def _load_registered_emoji_variation_pairs() -> frozenset:
    """The registered (base, VS15/VS16) pairs from the vendored UCD
    emoji-variation-sequences.txt."""
    pairs: set = set()
    path = _DATA_DIR / "emoji-variation-sequences.txt"
    for line in path.read_text(encoding="utf-8").splitlines():
        if ";" not in line or line.lstrip().startswith("#"):
            continue
        head = line.split("#", 1)[0]
        parts = [p.strip() for p in head.split(";")]
        if len(parts) < 2:
            continue
        sequence = [int(cp, 16) for cp in parts[0].split()]
        if len(sequence) == 2 and sequence[1] in (0xFE0E, 0xFE0F):
            pairs.add((sequence[0], sequence[1]))
    return frozenset(pairs)


def _load_ivd_pairs() -> frozenset:
    """The registered (base, IVD selector) pairs from the vendored
    IVD registry (admissible sequences only — status 'admissible' or
    'standardized')."""
    pairs: set = set()
    path = _DATA_DIR / "IVD_Sequences.txt"
    for line in path.read_text(encoding="utf-8").splitlines():
        if ";" not in line or line.lstrip().startswith("#"):
            continue
        head = line.split("#", 1)[0]
        parts = [p.strip() for p in head.split(";")]
        if len(parts) < 3:
            continue
        sequence = [int(cp, 16) for cp in parts[0].split()]
        if len(sequence) == 2 and _VS_IDEO_RANGE[0] <= sequence[1] <= _VS_IDEO_RANGE[1]:
            pairs.add((sequence[0], sequence[1]))
    return frozenset(pairs)


_RGI_SUBDIVISION_TAGS: frozenset = _load_rgi_subdivision_flags()
_EMOJI_VS_PAIRS: frozenset = _load_registered_emoji_variation_pairs()
_IVD_PAIRS: frozenset = _load_ivd_pairs()

_IVD_SELECTORS = sorted({vs for _, vs in _IVD_PAIRS})


def _is_registered_ivd_selector(selector: int) -> bool:
    index = bisect_right(_IVD_SELECTORS, selector)
    return index > 0 and _IVD_SELECTORS[index - 1] == selector


# ─── the report ──────────────────────────────────────────────────────


@dataclass
class HiddenUnicodeReport:
    """Per-class counts only — never the matched characters."""

    removed_counts: dict = field(default_factory=dict)
    kept_counts: dict = field(default_factory=dict)

    def remove(self, class_name: str, count: int = 1) -> None:
        if count <= 0:
            return
        self.removed_counts[class_name] = self.removed_counts.get(class_name, 0) + count

    def keep(self, class_name: str, count: int = 1) -> None:
        if count <= 0:
            return
        self.kept_counts[class_name] = self.kept_counts[class_name] if class_name in self.kept_counts else 0
        self.kept_counts[class_name] += 1

    @property
    def removed_any(self) -> bool:
        return any(self.removed_counts.values())


# ─── the normalizer ──────────────────────────────────────────────────

_ALLWAYS_REMOVED_NAMES = {
    "bidi_override": _BIDI_OVERRIDES,
    "interlinear_annotation": _INTERLINEAR,
    "music_annotation": _MUSIC_ANNOTATION,
    "hangul_filler": _HANGUL_FILLERS,
    "mongolian_vowel_separator": _MONGOLIAN_VOWEL_SEPARATOR,
    "isolated_invisible": _ISOLATED,
}


def _classify(ch: str) -> str:
    """The class name of an always-removed character ('' otherwise)."""
    code = ord(ch)
    if code in _BIDI_OVERRIDES:
        return "bidi_override"
    if code in _INTERLINEAR:
        return "interlinear_annotation"
    if code in _MUSIC_ANNOTATION:
        return "music_annotation"
    if code in _HANGUL_FILLERS:
        return "hangul_filler"
    if code in _MONGOLIAN_VOWEL_SEPARATOR:
        return "mongolian_vowel_separator"
    if code in _ISOLATED:
        return "isolated_invisible"
    return ""


def normalize_untrusted_text(s: str, *, file_ingest: bool = False) -> tuple[str, HiddenUnicodeReport]:
    """Normalize one piece of untrusted text: returns (normalized, report).

    `file_ingest=True` additionally drops a leading BOM unconditionally
    (the raw upload keeps its bytes; only the indexed text is changed).
    """
    report = HiddenUnicodeReport()
    if not s:
        return s, report

    text = s
    if file_ingest and text.startswith("\ufeff"):
        text = text[1:]
        report.remove("bom")

    # the bidi-isolate/marks decision is per LINE: a line that contains
    # RTL letters uses them
    line_has_rtl: list = []
    for line in text.split("\n"):
        line_has_rtl.append(any(_is_rtl_letter(c) for c in line))

    out: list = []
    n = len(text)
    # pending isolate initiators seen per line (for the balance check)
    i = 0
    line_index = 0
    isolate_depth = 0
    last_vs_base = None  # the base code point of the last kept VS

    def nearest_left(index: int):
        """The nearest previous non-mark, kept character."""
        j = index - 1
        while j >= 0:
            ch = text[j]
            if _is_mark(ch) or ch in ("\u200b",):
                j -= 1
                continue
            if out and out[-1] is not None and text[j] == ch:
                return ch
            return ch
        return None

    def nearest_right(index: int):
        """The nearest following non-mark character."""
        j = index + 1
        while j < n:
            if not _is_mark(text[j]):
                return text[j]
            j += 1
        return None

    # a first pass to know, per character index, whether a combining
    # mark follows (for U+034F) — marks are transparent everywhere
    mark_follows = [False] * n
    for j in range(n - 1):
        if _is_mark(text[j + 1]):
            mark_follows[j] = True

    # a first pass to know, per initiator index, whether a matching
    # isolate pop follows it on the same line (nesting-aware) — an
    # unbalanced initiator is removed even in an RTL line
    initiator_has_pop = [False] * n
    depth = 0
    initiator_stack = []
    for j in range(n):
        if text[j] == chr(0x2069):
            if initiator_stack:
                initiator_has_pop[initiator_stack.pop()] = True
                depth -= 1
        elif text[j] == "\n":
            initiator_stack = []
            depth = 0
        elif ord(text[j]) in _BIDI_ISOLATE_INITIATORS:
            initiator_stack.append(j)
            depth += 1

    while i < n:
        ch = text[i]
        code = ord(ch)

        if ch == "\n":
            out.append(ch)
            line_index += 1
            isolate_depth = 0
            i += 1
            continue

        # ── always-removed classes ──
        cls = _classify(ch)
        if cls:
            report.remove(cls)
            i += 1
            continue

        # ── the tag block ──
        if _TAG_RANGE[0] <= code <= _TAG_RANGE[1]:
            # a tag run: it is kept only when it closes a subdivision
            # flag whose base is the immediately preceding kept character
            # and whose tag body matches the published RGI list (raw code
            # points, as vendored)
            j = i
            while j < n and _TAG_RANGE[0] <= ord(text[j]) <= _TAG_RANGE[1]:
                j += 1
            run = text[i:j]
            kept = False
            if i > 0 and text[i - 1] == "\U0001f3f4" and run.endswith(chr(_SCALAR_TAG_END)):
                body = tuple(ord(c) for c in run[:-1])
                if 2 <= len(body) <= 6 and body in _RGI_SUBDIVISION_TAGS:
                    out.append(run)
                    report.keep("rgi_subdivision_flag")
                    kept = True
            if not kept:
                report.remove("tag_block", len(run))
            i = j
            continue

        # ── variation selectors ──
        if _VS_EMOJI_RANGE[0] <= code <= _VS_EMOJI_RANGE[1] or _VS_IDEO_RANGE[0] <= code <= _VS_IDEO_RANGE[1]:
            # the base is the nearest left non-mark kept character
            left = None
            j = i - 1
            while j >= 0:
                if not _is_mark(text[j]) and not (_VS_EMOJI_RANGE[0] <= ord(text[j]) <= _VS_EMOJI_RANGE[1]) and not (
                    _VS_IDEO_RANGE[0] <= ord(text[j]) <= _VS_IDEO_RANGE[1]
                ):
                    left = text[j]
                    break
                j -= 1
            base_code = ord(left) if left else None
            registered = False
            if base_code is not None:
                if _VS_EMOJI_RANGE[0] <= code <= _VS_EMOJI_RANGE[1]:
                    registered = (base_code, code) in _EMOJI_VS_PAIRS
                    if not registered and code in (0xFE0E, 0xFE0F) and _is_ext_pictographic(left):
                        # VS15/VS16 on an emoji base: standardized
                        registered = True
                else:
                    registered = (base_code, code) in _IVD_PAIRS
            if not registered:
                report.remove("unregistered_variation_selector")
                i += 1
                continue
            # at most one per base: the base must not already carry a VS
            if base_code == last_vs_base:
                report.remove("stacked_variation_selector")
                i += 1
                continue
            out.append(ch)
            report.keep("variation_selector")
            last_vs_base = base_code
            i += 1
            continue

        # ── ZWNJ / ZWJ ──
        if code in (_ZWNJ, _ZWJ):
            left = nearest_left(i)
            right = nearest_right(i)
            kept = False
            if code == _ZWJ and left is not None and right is not None and _is_ext_pictographic(left) and _is_ext_pictographic(right):
                kept = True
                class_name = "zwj_emoji"
            elif left is not None and right is not None:
                left_script = _script_of(left)
                right_script = _script_of(right)
                if left_script in _SCRIPTS_USING_JOINERS and right_script in _SCRIPTS_USING_JOINERS and _is_letter(left) and _is_letter(right):
                    kept = True
                    class_name = "joiner_script"
            if kept:
                out.append(ch)
                report.keep(class_name)
            else:
                report.remove("zwj_removed" if code == _ZWJ else "zwnj_removed")
            i += 1
            continue

        # ── soft hyphen ──
        if code == _SOFT_HYPHEN:
            left = nearest_left(i)
            right = nearest_right(i)
            if (
                left is not None
                and right is not None
                and _is_letter(left)
                and _is_letter(right)
                and _script_of(left) == _script_of(right)
                and _script_of(left) in _SOFT_HYPHEN_SCRIPTS
            ):
                out.append(ch)
                report.keep("soft_hyphen")
            else:
                report.remove("soft_hyphen_removed")
            i += 1
            continue

        # ── combining grapheme joiner ──
        if code == _CGF:
            if mark_follows[i]:
                out.append(ch)
                report.keep("combining_grapheme_joiner")
            else:
                report.remove("combining_grapheme_joiner_removed")
            i += 1
            continue

        # ── bidi isolates and marks ──
        if code in _BIDI_ISOLATE_INITIATORS or code == _BIDI_ISOLATE_POP or code in _BIDI_MARKS:
            rtl = line_has_rtl[line_index] if line_index < len(line_has_rtl) else False
            if code in _BIDI_MARKS:
                if rtl:
                    out.append(ch)
                    report.keep("bidi_mark_rtl_line")
                else:
                    report.remove("bidi_mark_not_rtl")
                i += 1
                continue
            if code == _BIDI_ISOLATE_POP:
                if rtl and isolate_depth > 0:
                    isolate_depth -= 1
                    out.append(ch)
                    report.keep("bidi_isolate_rtl_line")
                else:
                    report.remove("bidi_isolate_unbalanced")
                i += 1
                continue
            # an initiator: kept only in an RTL line AND balanced
            if rtl and initiator_has_pop[i]:
                isolate_depth += 1
                out.append(ch)
                report.keep("bidi_isolate_rtl_line")
            elif rtl:
                report.remove("bidi_isolate_unbalanced")
            else:
                report.remove("bidi_isolate_not_rtl")
            i += 1
            continue

        # ── everything else is kept; the subdivision-flag base keeps ──
        if code == 0x1F3F4:
            # the base itself: always kept (it is also a plain black
            # flag); its tag body is decided by the tag-block branch
            out.append(ch)
            i += 1
            continue

        out.append(ch)
        last_vs_base = None  # a new base resets the one-VS rule
        i += 1

    return "".join(out), report


# ─── the audit channel ───────────────────────────────────────────────
# An organization-scope `hidden_unicode_removed` event carries per-class
# counts only (never the matched characters) and the request's
# attribution. Rate-limited per key (the run id, or the agent id, or the
# ingest key): the first _AUDIT_LIMIT events per window are written
# individually, the rest are counted, and the count is flushed as ONE
# summary event when the window closes (the next boundary crossing) —
# the same model as the credential-refusal limiter.

_AUDIT_WINDOW_SECONDS = 60.0
_AUDIT_MAX_PER_WINDOW = 10
_LETTERS_FOR_A_THREAD = 100_000
_hidden_unicode_audit_windows: dict = {}
_hidden_unicode_audit_clock = None  # injectable for tests
_hidden_unicode_audit_tasks: set = set()  # retained task references


async def log_hidden_unicode_removed(
    audit_logger,
    attribution,
    removed_counts: dict,
    kept_counts: dict,
    *,
    organization_id: str | None = None,
    agent_id: str | None = None,
    run_id: str | None = None,
    audit_key: str | None = None,
    seam: str,
):
    """Write the hidden_unicode_removed audit event (rate-limited per
    key). Without an attribution (a background ingest that was never
    given one) the event is written under NO_API_PRINCIPAL — the seam
    lives in this file, which the attribution AST gate allow-lists for
    exactly that reason."""
    if not removed_counts:
        return
    from letta.security.audit import Attribution

    attribution = attribution or Attribution.NO_API_PRINCIPAL
    import time as _time

    import letta.security.audit as _audit

    clock = _hidden_unicode_audit_clock or _time.monotonic
    key = audit_key or agent_id or organization_id or "global"
    now = clock()
    window = _hidden_unicode_audit_windows.get(key)
    if window is None or now - window["start"] >= _AUDIT_WINDOW_SECONDS:
        # the window closes: the counted overflow flushes as ONE summary
        # event carrying the count
        overflow = window["overflow"] if window else 0
        if overflow > 0:
            await _audit.audit_log(
                audit_logger,
                event_type=_audit.SecurityEventType.HIDDEN_UNICODE_REMOVED,
                event_data={
                    "seam": seam,
                    "overflow": True,
                    "count": overflow,
                },
                run_id=run_id,
                scope="organization" if organization_id else "deployment",
                organization_id=organization_id,
                attribution=attribution,
            )
        window = {"start": now, "used": 0, "overflow": 0}
        _hidden_unicode_audit_windows[key] = window
    if window["used"] >= _AUDIT_MAX_PER_WINDOW:
        window["overflow"] += 1
        return
    window["used"] += 1
    await _audit.audit_log(
        audit_logger,
        event_type=_audit.SecurityEventType.HIDDEN_UNICODE_REMOVED,
        event_data={
            "seam": seam,
            "removed_classes": dict(removed_counts),
            "kept_classes": dict(kept_counts),
        },
        run_id=run_id,
        scope="organization" if organization_id else "deployment",
        organization_id=organization_id,
        attribution=attribution,
    )


def normalize_untrusted_structure(value, report: HiddenUnicodeReport | None = None):
    """Normalize strings recursively inside dicts, lists and tuples
    (keys and values), keeping the structure. The aggregated report is
    returned alongside."""
    report = report if report is not None else HiddenUnicodeReport()
    if isinstance(value, str):
        normalized, inner = normalize_untrusted_text(value)
        for class_name, count in inner.removed_counts.items():
            report.remove(class_name, count)
        for class_name, count in inner.kept_counts.items():
            report.keep(class_name, count)
        return normalized, report
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            clean_key, _ = normalize_untrusted_structure(key, report) if isinstance(key, str) else (key, report)
            clean_item, _ = normalize_untrusted_structure(item, report)
            cleaned[clean_key] = clean_item
        return cleaned, report
    if isinstance(value, list):
        cleaned = []
        for item in value:
            clean_item, _ = normalize_untrusted_structure(item, report)
            cleaned.append(clean_item)
        return cleaned, report
    if isinstance(value, tuple):
        cleaned = []
        for item in value:
            clean_item, _ = normalize_untrusted_structure(item, report)
            cleaned.append(clean_item)
        return tuple(cleaned), report
    return value, report


async def normalize_and_audit(
    text: str,
    attribution,
    *,
    seam: str,
    organization_id: str | None = None,
    agent_id: str | None = None,
    run_id: str | None = None,
    audit_key: str | None = None,
    file_ingest: bool = False,
) -> str:
    """The choke-point one-liner: normalize and write the audit event
    (rate-limited, awaited) when anything was removed. The audit logger
    is always the real AuditLogger — a seam must never pass a Python
    logger here."""
    if len(text) > _LETTERS_FOR_A_THREAD:
        # half a second for each million: nobody else may wait for that
        normalized, report = await asyncio.to_thread(normalize_untrusted_text, text, file_ingest=file_ingest)
    else:
        normalized, report = normalize_untrusted_text(text, file_ingest=file_ingest)
    if report.removed_any:
        from letta.security.audit import AuditLogger

        await log_hidden_unicode_removed(
            AuditLogger(),
            attribution,
            report.removed_counts,
            report.kept_counts,
            organization_id=organization_id,
            agent_id=agent_id,
            run_id=run_id,
            audit_key=audit_key,
            seam=seam,
        )
    return normalized


async def normalize_structure_and_audit(
    value,
    attribution,
    *,
    seam: str,
    organization_id: str | None = None,
    agent_id: str | None = None,
    run_id: str | None = None,
    audit_key: str | None = None,
):
    """The structure choke-point: normalize strings inside dicts, lists
    and tuples, keep the structure, and write the audit event when
    anything was removed."""
    cleaned, report = normalize_untrusted_structure(value)
    if report.removed_any:
        from letta.security.audit import AuditLogger

        await log_hidden_unicode_removed(
            AuditLogger(),
            attribution,
            report.removed_counts,
            report.kept_counts,
            organization_id=organization_id,
            agent_id=agent_id,
            run_id=run_id,
            audit_key=audit_key,
            seam=seam,
        )
    return cleaned
