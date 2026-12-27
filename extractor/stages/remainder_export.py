"""Plan all unselected clean speech for review without applying identity gates."""
from __future__ import annotations

from bisect import bisect_right, bisect_left
import math

from ..types import TimeSpan


def _sample_intervals(spans, sample_rate):
    intervals = []
    for span in spans:
        start, end = (span.start, span.end) if hasattr(span, 'start') else span
        if not all(math.isfinite(v) for v in (start, end)) or not 0 <= start < end:
            raise ValueError('Expected a finite, positive, nonnegative audio interval')
        start, end = round(start * sample_rate), round(end * sample_rate)
        # A positive sub-sample proposal contains no exportable samples.
        if end > start:
            intervals.append((start, end))
    return sorted(set(intervals))


def remaining_spans(clean_spans, selected_spans, blocked=(), sample_rate=16000, *,
                    minimum_seconds: float = 0.0, change_points=()):
    """Subtract selected/blocked unions, optionally discarding short remnants.

    Adjacent proposals retain their sentence boundaries. An overlapping
    proposal can extend the preceding sentence with a contiguous short tail.
    Other short pieces leave their samples available to later proposals.
    Invalid geometry raises instead of silently dropping an exclusion mask.
    """
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError('Sample rate must be a positive integer')
    if not math.isfinite(minimum_seconds) or minimum_seconds < 0:
        raise ValueError('Minimum duration must be finite and nonnegative')
    clean = _sample_intervals(clean_spans, sample_rate)
    # A broader VAD/subtitle proposal must not swallow the second or later handoff.
    cuts = {round(t * sample_rate) for t in change_points}
    cuts.update({a for a, _ in clean} & {b for _, b in clean})
    if cuts:
        points = sorted(cuts)
        partitioned = []
        for start, end in clean:
            inside = points[bisect_right(points, start):bisect_left(points, end)]
            bounds = [start, *inside, end]
            partitioned.extend(zip(bounds, bounds[1:]))
        clean = sorted(set(partitioned))
    excluded = _sample_intervals(selected_spans, sample_rate)
    excluded.extend(_sample_intervals(blocked, sample_rate))
    masks = []
    for start, end in sorted(excluded):
        if masks and start <= masks[-1][1]:
            masks[-1] = (masks[-1][0], max(end, masks[-1][1]))
        else:
            masks.append((start, end))

    remaining = []
    covered_until = last_end = 0
    mask_index = 0
    for start, end in clean:
        eff_start = max(start, covered_until)
        if end <= eff_start:
            continue
        while mask_index < len(masks) and masks[mask_index][1] <= eff_start:
            mask_index += 1
        pieces = []
        cursor = eff_start
        index = mask_index
        while index < len(masks) and masks[index][0] < end:
            left, right = masks[index]
            if left > cursor:
                pieces.append((cursor, left))
            cursor = max(cursor, right)
            if cursor >= end:
                break
            index += 1
        if cursor < end:
            pieces.append((cursor, end))
        if minimum_seconds > 0:
            if start < covered_until and remaining and pieces:
                a, b = pieces[0]
                if a == covered_until == last_end and (b - a) / sample_rate < minimum_seconds - 1e-9:
                    remaining[-1] = TimeSpan(remaining[-1].start, b / sample_rate)
                    covered_until = last_end = b
                    pieces = pieces[1:]
            pieces = [(a, b) for a, b in pieces if (b - a) / sample_rate >= minimum_seconds - 1e-9]
        if pieces:
            remaining.extend(TimeSpan(a / sample_rate, b / sample_rate) for a, b in pieces)
            covered_until = last_end = pieces[-1][1]
    return remaining
