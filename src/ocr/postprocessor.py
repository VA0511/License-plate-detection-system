"""Vietnamese plate normalization and multi-frame voting (FR-07, FR-08).

Normalization
-------------
OCR lines are upper-cased, ``Đ`` becomes ``D`` and every separator is dropped,
then the result is matched against the civilian plate layouts:

* one line (cars):  ``51F-617.12``, ``51F-6171``, ``51LD-123.45``
  -> province (2 digits) + series (1-2 letters) + number (4-5 digits)
* two lines (motorbikes, square car plates): ``59-C1`` / ``162.74``, ``51F`` / ``617.12``
  -> top: province + series (1-2 letters, optional digit); bottom: number (4-5 digits)

Rule 4 of the requirements forbids forcing an invalid read into a valid plate.
The only change made is replacing a well-known look-alike character (``O``/``0``,
``B``/``8``...) where the layout fixes whether a position is a digit or a letter,
and each such change is listed in ``PlateText.corrections``. The raw OCR text is
always kept. Anything that still does not match stays ``is_valid=False``.

Voting
------
``PlateVoter`` collects the reads of one track and returns a consensus with a
status of ``confirmed``, ``uncertain`` or ``unread`` (rule 5).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

# Letters used in Vietnamese plate series (I, J, O, Q, W are not used).
SERIES_LETTERS = frozenset("ABCDEFGHKLMNPRSTUVXYZ")
# Only well-known OCR look-alikes; anything else is left invalid rather than guessed.
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "B": "8"}
TO_LETTER = {"0": "D", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}

ONE_LINE = "one_line"
TWO_LINE = "two_line"


@dataclass(frozen=True)
class PlateText:
    raw: str
    """OCR output, lines joined with ' / ' (never modified)."""
    compact: str
    """Upper-case letters and digits only, after recorded corrections."""
    formatted: str | None
    """Display form such as 51F-617.12 or 59-C1 162.74 (None if invalid)."""
    is_valid: bool
    plate_type: str | None
    corrections: tuple[str, ...] = ()
    """Look-alike replacements made, e.g. 'O->0@3' (character, new character, position in compact)."""
    line_break: int | None = None
    """For two-line plates: index in ``compact`` where the bottom line starts."""


def clean_line(text: str) -> str:
    text = text.upper().replace("Đ", "D").replace("đ", "D")
    return re.sub(r"[^A-Z0-9]", "", text)


def _coerce(text: str, kinds: str, allow: bool) -> tuple[str, list[str]] | None:
    """Make ``text`` follow ``kinds``: 'd' digit, 'l' series letter, 'L' series letter that
    must be read as a letter (no look-alike replacement; used for the rare second letter).

    Returns the coerced text and the list of corrections, or None if impossible.
    """
    if len(text) != len(kinds):
        return None
    out, fixes = [], []
    for i, (ch, kind) in enumerate(zip(text, kinds)):
        if kind == "d":
            if ch.isdigit():
                out.append(ch)
            elif allow and ch in TO_DIGIT:
                out.append(TO_DIGIT[ch])
                fixes.append(f"{ch}->{TO_DIGIT[ch]}@{i}")
            else:
                return None
        else:  # 'l' or 'L'
            if ch in SERIES_LETTERS:
                out.append(ch)
            elif allow and kind == "l" and ch in TO_LETTER:
                out.append(TO_LETTER[ch])
                fixes.append(f"{ch}->{TO_LETTER[ch]}@{i}")
            else:
                return None
    return "".join(out), fixes


def _best_layout(text: str, layouts: list[tuple[str, ...]], allow: bool):
    """Try each (kinds, name...) layout; keep the one needing the fewest corrections (first wins ties)."""
    best = None
    for layout in layouts:
        result = _coerce(text, layout[0], allow)
        if result is not None and (best is None or len(result[1]) < len(best[0][1])):
            best = (result, layout)
    return best


def _format_number(number: str) -> str:
    return f"{number[:3]}.{number[3:]}" if len(number) == 5 else number


def _province_ok(compact: str) -> bool:
    return 11 <= int(compact[:2]) <= 99


# Layout strings: province digits + series + number digits.
_ONE_LINE_LAYOUTS = [("dd" + s + "d" * n, s, n) for s in ("l", "lL") for n in (5, 4)]
_ONE_LINE_LAYOUTS.sort(key=lambda layout: len(layout[1]))  # prefer 1-letter series on ties (51F-123.45)
# Top line of two-line plates; on ties prefer the motorbike form 59-C1 over 59-CD.
_TOP_LAYOUTS = [("ddld",), ("ddl",), ("ddlL",), ("ddlLd",)]


def normalize_plate(lines: list[str], allow_corrections: bool = True) -> PlateText:
    """Turn OCR text lines (top to bottom) into a normalized Vietnamese plate."""
    raw_lines = [line.strip() for line in lines if line and line.strip()]
    raw = " / ".join(raw_lines)
    cleaned = [clean_line(line) for line in raw_lines]
    cleaned = [line for line in cleaned if line]
    invalid = PlateText(raw=raw, compact="".join(cleaned), formatted=None, is_valid=False, plate_type=None)
    if not cleaned:
        return invalid

    if len(cleaned) == 1:
        text = cleaned[0]
        best = _best_layout(text, _ONE_LINE_LAYOUTS, allow_corrections)
        if best is None:
            return invalid
        (compact, fixes), (_, series_kinds, number_len) = best
        if not _province_ok(compact):
            return invalid
        series = compact[2:2 + len(series_kinds)]
        number = compact[2 + len(series_kinds):]
        return PlateText(raw, compact, f"{compact[:2]}{series}-{_format_number(number)}", True, ONE_LINE, tuple(fixes))

    top, bottom = cleaned[0], "".join(cleaned[1:])
    best_top = _best_layout(top, _TOP_LAYOUTS, allow_corrections)
    best_bottom = _best_layout(bottom, [("ddddd",), ("dddd",)], allow_corrections)
    if best_top is None or best_bottom is None:
        return invalid
    (top_text, top_fixes), _ = best_top
    (bottom_text, bottom_fixes), _ = best_bottom
    compact = top_text + bottom_text
    if not _province_ok(compact):
        return invalid
    fixes = top_fixes + [f"{f.split('@')[0]}@{int(f.split('@')[1]) + len(top_text)}" for f in bottom_fixes]
    series = top_text[2:]
    formatted = f"{top_text[:2]}-{series} {_format_number(bottom_text)}" if any(c.isdigit() for c in series) \
        else f"{top_text[:2]}{series}-{_format_number(bottom_text)}"
    return PlateText(raw, compact, formatted, True, TWO_LINE, tuple(fixes), line_break=len(top_text))


# ---------------------------------------------------------------------- voting


CONFIRMED = "confirmed"
UNCERTAIN = "uncertain"
UNREAD = "unread"


@dataclass(frozen=True)
class VoteResult:
    status: str
    """confirmed / uncertain / unread"""
    text: str | None
    """Formatted consensus plate (None when no valid read exists)."""
    compact: str | None
    confidence: float
    """Position agreement x mean OCR confidence of the agreeing reads (0..1)."""
    observations: int
    """Valid reads that took part in the vote."""
    total_reads: int
    """All reads, including ones that did not match a plate layout."""
    raw: str | None
    """Raw OCR text of the most confident read that supports the result."""


@dataclass
class _Read:
    plate: PlateText
    confidence: float


@dataclass
class _TrackVotes:
    reads: list = field(default_factory=list)


class PlateVoter:
    """Collect OCR reads per track and vote on the final plate."""

    def __init__(self, enabled: bool = True, minimum_observations: int = 3, minimum_confidence: float = 0.5,
                 maximum_observations: int = 12) -> None:
        self.enabled = bool(enabled)
        self.minimum_observations = max(1, int(minimum_observations))
        self.minimum_confidence = float(minimum_confidence)
        self.maximum_observations = max(1, int(maximum_observations))
        self._tracks: dict[int, _TrackVotes] = defaultdict(_TrackVotes)

    @classmethod
    def from_config(cls, ocr_config: dict) -> "PlateVoter":
        voting = ocr_config.get("multi_frame_voting", {})
        return cls(
            enabled=voting.get("enabled", True),
            minimum_observations=voting.get("minimum_observations", 3),
            minimum_confidence=voting.get("minimum_confidence", 0.5),
            maximum_observations=voting.get("maximum_observations", 12),
        )

    def add(self, track_id: int, plate: PlateText, confidence: float) -> None:
        self._tracks[track_id].reads.append(_Read(plate, float(confidence)))

    def valid_count(self, track_id: int) -> int:
        votes = self._tracks.get(track_id)
        return sum(1 for r in votes.reads if r.plate.is_valid) if votes else 0

    def is_saturated(self, track_id: int) -> bool:
        """True once the track has as many valid reads as the vote will use."""
        return self.valid_count(track_id) >= self.maximum_observations

    def forget(self, track_id: int) -> None:
        self._tracks.pop(track_id, None)

    def result(self, track_id: int) -> VoteResult:
        votes = self._tracks.get(track_id)
        reads = votes.reads if votes else []
        if not reads:
            return VoteResult(UNREAD, None, None, 0.0, 0, 0, None)
        valid = sorted((r for r in reads if r.plate.is_valid), key=lambda r: r.confidence, reverse=True)
        valid = valid[:self.maximum_observations]
        if not valid:
            best_raw = max(reads, key=lambda r: r.confidence).plate.raw
            return VoteResult(UNCERTAIN, None, None, 0.0, 0, len(reads), best_raw or None)

        if not self.enabled:
            best = valid[0]
            status = CONFIRMED if best.confidence >= self.minimum_confidence else UNCERTAIN
            return VoteResult(status, best.plate.formatted, best.plate.compact, best.confidence, 1, len(reads),
                              best.plate.raw)

        # Reads with the same layout, length and line split can be compared character by character.
        groups: dict[tuple, list[_Read]] = defaultdict(list)
        for read in valid:
            groups[(read.plate.plate_type, len(read.plate.compact), read.plate.line_break)].append(read)
        group = max(groups.values(), key=lambda g: (sum(r.confidence for r in g), len(g)))

        consensus, agreement = [], []
        for position in range(len(group[0].plate.compact)):
            weights: dict[str, float] = defaultdict(float)
            for read in group:
                weights[read.plate.compact[position]] += read.confidence
            char, weight = max(weights.items(), key=lambda kv: kv[1])
            consensus.append(char)
            agreement.append(weight / sum(weights.values()))
        compact = "".join(consensus)

        exact = [r for r in group if r.plate.compact == compact]
        reference = exact[0] if exact else group[0]
        formatted = normalize_plate(_split_like(compact, reference.plate), allow_corrections=False).formatted
        mean_conf = sum(r.confidence for r in group) / len(group)
        confidence = (sum(agreement) / len(agreement)) * mean_conf
        status = CONFIRMED if (formatted and len(group) >= self.minimum_observations
                               and confidence >= self.minimum_confidence) else UNCERTAIN
        return VoteResult(status, formatted, compact, round(confidence, 4), len(group), len(reads), reference.plate.raw)


def _split_like(compact: str, reference: PlateText) -> list[str]:
    """Rebuild the line structure of ``reference`` for a consensus string of the same length."""
    if reference.plate_type == TWO_LINE and reference.line_break:
        return [compact[:reference.line_break], compact[reference.line_break:]]
    return [compact]
