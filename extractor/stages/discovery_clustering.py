"""Unsupervised episode clustering. Each view contains unit speaker embeddings."""
from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations

import numpy as np


def unit(vector):
    norm = float(np.linalg.norm(vector))
    return vector / norm if np.isfinite(norm) and norm > 1e-12 else None


def _usable_views(vector):
    """A missing or degenerate embedding cannot corroborate an identity."""
    views = []
    for k in range(4):
        value = vector[k] if vector is not None and k < len(vector) else None
        if value is not None:
            value = np.asarray(value)
            power = float(value @ value) if value.ndim == 1 else 0.0
            if not np.isfinite(power) or power <= 1e-24:
                value = None
        views.append(value)
    return tuple(views)


def _has_voice(channels):
    return channels[0] is not None and channels[1] is not None


def informative_views(vectors, anchors):
    """Detect flat optional views on a bounded, evenly spaced sample of anchor turns."""
    vectors = [_usable_views(row) for row in vectors]
    active = [True, True]
    for channel in (2, 3):
        values = [vectors[i][channel] for i in anchors if vectors[i][channel] is not None]
        if len(values) < 3:
            active.append(False)
            continue
        sample = np.stack([values[i] for i in np.linspace(0, len(values) - 1, min(192, len(values)), dtype=int)])
        similarities = (sample @ sample.T)[np.triu_indices(len(sample), 1)]
        low, high = np.percentile(similarities, [5, 95])
        active.append(high - low >= 0.18)
    return [tuple(v if enabled else None for v, enabled in zip(row, active)) for row in vectors]


def similarities(left, right):
    return tuple(float(a @ b) if a is not None and b is not None else None
                 for a, b in zip(left, right))


def _add_views(left, right):
    return tuple(a if b is None else b if a is None else a + b for a, b in zip(left, right))


def _array_affinity(fn):
    """Opt this exact function into batching, even if a scalar wrapper copies its attributes."""
    fn._array_affinity = fn
    return fn


@_array_affinity
def affinity(scores):
    p, s, ac, va = scores
    if ac is not None and va is not None:
        return 0.16*p + 0.20*s + 0.34*ac + 0.30*va
    if ac is not None:
        return 0.40*p + 0.35*s + 0.25*ac
    if va is not None:
        return 0.32*p + 0.33*s + 0.35*va
    return 0.55*p + 0.45*s


@dataclass
class _DiscoveryGroup:
    cluster_id: int
    member_ids: list[int]
    sums: tuple
    counts: tuple
    means: tuple
    centers: tuple
    cohesion: tuple
    core_ids: frozenset[int] = frozenset()
    _loo_cache: object = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def from_members(cls, cluster_id, member_ids, vectors):
        ids = sorted(member_ids)
        rows = [_usable_views(vectors[i]) for i in ids]
        totals, counts = [], []
        for k in range(4):
            valid = [row[k] for row in rows if row[k] is not None]
            totals.append(np.sum(valid, axis=0) if valid else None)
            counts.append(len(valid))
        return cls.from_sums(cluster_id, ids, totals, counts)

    @classmethod
    def from_sums(cls, cluster_id, ids, sums, counts):
        means = tuple(v / n if n else None for v, n in zip(sums, counts))
        centers = tuple(unit(v) if v is not None else None for v in sums)
        # Mean off-diagonal dot product of all unit members, without a pair matrix.
        cohesion = tuple((float(v @ v) - n) / (n * (n - 1)) if n > 1 else 1.0
                         for v, n in zip(sums, counts))
        return cls(cluster_id, ids, tuple(sums), tuple(counts), means, centers, cohesion)

    def join(self, other):
        merged = self.from_sums(min(self.cluster_id, other.cluster_id), sorted(self.member_ids + other.member_ids),
                                _add_views(self.sums, other.sums), _add_views(self.counts, other.counts))
        merged.core_ids = self.core_ids | other.core_ids
        return merged

    @property
    def p_cent(self):
        return self.centers[0]

    @property
    def s_cent(self):
        return self.centers[1]

    def leave_one_out(self, vector):
        vector = _usable_views(vector)
        return tuple(center if v is None else unit(total - v) if count > 1 else None
                     for v, total, count, center in zip(vector, self.sums, self.counts, self.centers))

    def merge_score(self, other, *, anchor=False, weight_fn=affinity):
        # The dot product of arithmetic means equals average linkage. The dot
        # product of unit means divides it by both concentrations r_A * r_B.
        centers = similarities(self.centers, other.centers)
        if not _has_voice(centers):
            return None
        p, s, ac, va = centers
        if anchor:
            if p < 0.40 or s < 0.26 or (ac is not None and ac < 0.29) or (va is not None and va < 0.17):
                return None
            linkage = similarities(self.means, other.means)
            if len(self.member_ids) + len(other.member_ids) > 2:
                # A bridge cannot connect two tight modes via a single neighbor.
                weak = [v is not None and v < 0.55 * min(a, b)
                        for v, a, b in zip(linkage, self.cohesion, other.cohesion)]
                # In dual-view mode let the other voice encoder corroborate a
                # noisy CAM++ tail; the secondary centroid floor still applies.
                if (all(weak[:2]) if ac is None and va is None else any(weak[1:])):
                    return None
            score = weight_fn(linkage)
            floor = 0.38 if ac is not None and va is not None else 0.51 if ac is None and va is None else 0.46
        else:
            score = weight_fn(centers)
            if ac is not None and va is not None:
                if p < 0.48 or s < 0.42 or ac < 0.57 or va < 0.39:
                    return None
                floor = 0.61
            else:
                if p < 0.78 or s < 0.75:
                    return None
                # Two established cores need independent CAM++ support when the
                # specialist views are absent; ERes2Net alone can collapse voices.
                if ac is None and va is None and min(len(self.member_ids), len(other.member_ids)) >= 4:
                    if p < 0.83 or s < 0.80:
                        return None
                if ac is not None and ac < (0.58 if p >= 0.84 and s >= 0.80 else 0.62):
                    return None
                if va is not None and va < 0.44:
                    return None
                floor = 0.78 if ac is None and va is None else 0.75
        return score if score >= floor else None


def separation_stats(
    left: _DiscoveryGroup, right: _DiscoveryGroup, *, weight_fn=affinity,
) -> tuple[float, float, float, tuple[bool, bool, bool, bool]] | None:
    """Directional gaps to average linkage, their mean and the sampling noise scale."""
    valid = tuple(
        left.counts[k] >= 2 and right.counts[k] >= 2
        and left.means[k] is not None and right.means[k] is not None
        and (k < 2 or (2 * left.counts[k] >= len(left.member_ids)
                       and 2 * right.counts[k] >= len(right.member_ids)))
        for k in range(4)
    )
    if not (valid[0] and valid[1]):
        return None
    linkage = tuple(float(left.means[k] @ right.means[k]) if ok else None
                    for k, ok in enumerate(valid))

    def gap(group):
        return weight_fn(tuple(h - link if link is not None else None
                               for h, link in zip(group.cohesion, linkage)))

    g_left, g_right = gap(left), gap(right)
    noise = weight_fn(tuple(
        max(0.0, 1.0 - left.cohesion[k]) / left.counts[k]
        + max(0.0, 1.0 - right.cohesion[k]) / right.counts[k] if ok else None
        for k, ok in enumerate(valid)
    ))
    return min(g_left, g_right), 0.5 * (g_left + g_right), noise, valid


@dataclass
class _LooCache:
    # Keeping the source alive also prevents id reuse after a caller swaps batches.
    vectors: Sequence
    length: int
    present: np.ndarray
    idx: tuple[np.ndarray, ...]
    matrices: tuple[np.ndarray | None, ...]
    own_valid: np.ndarray
    own_cos: np.ndarray


def _get_loo_cache(group: _DiscoveryGroup, vectors) -> _LooCache:
    cache = group._loo_cache
    if cache is not None and cache.vectors is vectors and cache.length == len(vectors):
        return cache

    rows = [_usable_views(vectors[i]) for i in group.member_ids]
    present = np.array([[row[k] is not None for row in rows] for k in range(4)], dtype=bool)
    idx = tuple(np.flatnonzero(mask) for mask in present)
    matrices = tuple(np.asarray([rows[i][k] for i in ids], dtype=np.float64) if ids.size else None
                     for k, ids in enumerate(idx))
    own_valid = np.zeros_like(present)
    own_cos = np.zeros(present.shape, dtype=np.float64)
    for k, matrix in enumerate(matrices):
        if matrix is None or group.counts[k] <= 1:
            continue
        total = np.asarray(group.sums[k], dtype=np.float64)
        dot_sum = matrix @ total
        sq_x = np.einsum("ij,ij->i", matrix, matrix)
        sum_sq = float(total @ total)
        loo_sq = sum_sq - 2.0 * dot_sum + sq_x
        # The difference of rounded dot products loses precision near cancellation.
        stable = np.isfinite(loo_sq) & (loo_sq > 1e-4 * max(sum_sq, 1.0))
        ids = idx[k][stable]
        own_valid[k, ids] = True
        own_cos[k, ids] = (dot_sum[stable] - sq_x[stable]) / np.sqrt(loo_sq[stable])
        for pos in idx[k][~stable]:
            probe = rows[pos][k]
            center = unit(group.sums[k] - probe)
            if center is not None:
                own_valid[k, pos] = True
                own_cos[k, pos] = float(probe @ center)

    group._loo_cache = _LooCache(vectors, len(vectors), present, idx, matrices, own_valid, own_cos)
    return group._loo_cache


def _member_loo_win_rate(
    group: _DiscoveryGroup, other: _DiscoveryGroup, vectors,
    valid: tuple[bool, bool, bool, bool], *, weight_fn=affinity, min_scored: int = 3,
) -> float:
    """Compare each probe on the exact same views for both candidate identities."""
    required = max(1, min_scored, (len(group.member_ids) + 1) // 2)

    def scalar_win(i):
        row = _usable_views(vectors[i])
        own = group.leave_one_out(row)
        probe = tuple(v if ok and a is not None and b is not None else None
                      for v, ok, a, b in zip(row, valid, own, other.centers))
        if not _has_voice(probe):
            return None
        return weight_fn(similarities(probe, own)) > weight_fn(similarities(probe, other.centers))

    if getattr(weight_fn, "_array_affinity", None) is not weight_fn:
        # Rounding or other discontinuities can amplify even a tiny dot-product error.
        votes = [win for i in group.member_ids if (win := scalar_win(i)) is not None]
        return sum(votes) / len(votes) if len(votes) >= required else 0.0

    cache = _get_loo_cache(group, vectors)
    shared = [valid[k] and other.centers[k] is not None and cache.matrices[k] is not None
              for k in range(4)]
    pair_ok = cache.own_valid & np.asarray(shared)[:, None]
    scorable = pair_ok[0] & pair_ok[1]
    scored = int(scorable.sum())
    if scored < required:
        return 0.0

    own_cos = cache.own_cos
    other_cos = np.zeros_like(own_cos)
    for k, enabled in enumerate(shared):
        if enabled:
            other_cos[k, cache.idx[k]] = cache.matrices[k] @ other.centers[k]

    if pair_ok.all():
        own_scores, other_scores = weight_fn(own_cos), weight_fn(other_cos)
    else:
        own_scores = np.zeros(len(group.member_ids))
        other_scores = np.zeros_like(own_scores)
        # Each batch has a fixed missing-view mask for both identities.
        for ac, va in ((True, True), (True, False), (False, True), (False, False)):
            mask = scorable & (pair_ok[2] == ac) & (pair_ok[3] == va)
            if not mask.any():
                continue
            enabled = (True, True, ac, va)
            own = tuple(col[mask] if use else None for col, use in zip(own_cos, enabled))
            rival = tuple(col[mask] if use else None for col, use in zip(other_cos, enabled))
            own_scores[mask] = weight_fn(own)
            other_scores[mask] = weight_fn(rival)

    wins = own_scores > other_scores
    # A strict win at a tie depends on the original dtype and dot-product order.
    for pos in np.flatnonzero(scorable & (np.abs(own_scores - other_scores) <= 1e-5)):
        wins[pos] = scalar_win(group.member_ids[pos])
    return np.count_nonzero(wins) / scored


def _loo_confirmed(left, right, vectors, valid, floor, weight_fn):
    if len(left.member_ids) > len(right.member_ids):
        left, right = right, left
    return vectors is None or (
        _member_loo_win_rate(left, right, vectors, valid, weight_fn=weight_fn) >= floor
        and _member_loo_win_rate(right, left, vectors, valid, weight_fn=weight_fn) >= floor
    )


def are_distinct_identities(
    left: _DiscoveryGroup, right: _DiscoveryGroup, vectors=None, *, min_members: int = 3,
    g_floor: float = 0.06, dt_floor: float = 1.0, loo_floor: float = 0.90, weight_fn=affinity,
) -> bool:
    """Veto a merge only when both groups independently favor their own members."""
    if min(len(left.member_ids), len(right.member_ids)) < min_members:
        return False
    stats = separation_stats(left, right, weight_fn=weight_fn)
    if stats is None:
        return False
    gap, delta, noise, valid = stats
    if gap < g_floor or delta < dt_floor * noise:
        return False
    return _loo_confirmed(left, right, vectors, valid, loo_floor, weight_fn)


def has_core_conflict(
    left_ids: frozenset[int], right_ids: frozenset[int], conflicts: set[tuple[int, int]] | None,
) -> bool:
    if not conflicts:
        return False
    return any((a, b) in conflicts or (b, a) in conflicts for a in left_ids for b in right_ids)


def build_core_conflicts(
    groups, vectors=None, *, min_members: int = 3, g_floor: float = 0.06,
    dt_floor: float = 1.0, loo_floor: float = 0.90, weight_fn=affinity,
) -> tuple[list, set[tuple[int, int]]]:
    """Freeze mature identities before smaller additions can shift their centers."""
    stamped, cores = [], []
    for group in groups:
        if len(group.member_ids) >= min_members:
            if not group.core_ids:
                group = replace(group, core_ids=frozenset({group.cluster_id}))
            cores.append(group)
        stamped.append(group)
    conflicts = set()
    for left, right in combinations(cores, 2):
        if are_distinct_identities(left, right, vectors, min_members=min_members, g_floor=g_floor,
                                   dt_floor=dt_floor, loo_floor=loo_floor, weight_fn=weight_fn):
            conflicts.update((min(a, b), max(a, b)) for a in left.core_ids for b in right.core_ids)
    return stamped, conflicts


def distinct_fragment_voices(fragment, parent, vectors, *, weight_fn=affinity):
    """A strong two-sided gap can protect a small cast member even at high sampling noise."""
    if min(len(fragment.member_ids), len(parent.member_ids)) < 3:
        return False
    if are_distinct_identities(fragment, parent, vectors, weight_fn=weight_fn):
        return True
    stats = separation_stats(fragment, parent, weight_fn=weight_fn)
    if stats is None:
        return False
    gap, delta, noise, valid = stats
    # When delta >= noise a gap this large already went through the same member vote.
    return gap >= 0.10 and delta < noise and _loo_confirmed(fragment, parent, vectors, valid, 0.90, weight_fn)


def agglomerate(groups, *, anchor=False, vectors=None, conflicts=None, weight_fn=affinity):
    """Pop the strongest admissible edge. Recompute all edges incident to a merge."""
    live = dict(enumerate(groups))
    edges = []

    def consider(i, j):
        left, right = live[i], live[j]
        score = left.merge_score(right, anchor=anchor)
        if score is None:
            return
        # Anchor edges already use average linkage and relative cohesion. Freeze
        # competing identities only after these initial voice modes have formed.
        if not anchor and isinstance(left, _DiscoveryGroup) and isinstance(right, _DiscoveryGroup):
            if has_core_conflict(left.core_ids, right.core_ids, conflicts):
                return
            if are_distinct_identities(left, right, vectors, weight_fn=weight_fn):
                return
        heapq.heappush(edges, (-score, i, j))

    for j in live:
        for i in range(j):
            consider(i, j)
    new_id = len(live)
    while edges:
        _, i, j = heapq.heappop(edges)
        if i not in live or j not in live:
            continue
        combined = live.pop(i).join(live.pop(j))
        live[new_id] = combined
        for i in live:
            if i != new_id:
                consider(i, new_id)
        new_id += 1
    return sorted(live.values(), key=lambda g: g.cluster_id)


def attachment_ok(scores, *, weight_fn=affinity):
    p, s, ac, va = scores
    if ac is not None and va is not None:
        return p >= 0.36 and s >= 0.27 and ac >= 0.33 and va >= 0.20 and weight_fn(scores) >= 0.44
    return (p >= 0.58 and s >= 0.44 and (ac is None or ac >= 0.34)
            and (va is None or va >= 0.24) and weight_fn(scores) >= 0.55)


def ranked_matches(vector, groups):
    matches = []
    for g in groups:
        channels = similarities(vector, g.centers)
        if _has_voice(channels):
            matches.append((affinity(channels), g.cluster_id, channels))
    matches.sort(key=lambda t: (-t[0], t[1]))
    return matches


def attach_loose(vector, majors):
    matches = ranked_matches(_usable_views(vector), majors)
    if not matches:
        return None
    score, dest, channels = matches[0]
    margin = min((_common_view_margin(channels, rival[2]) for rival in matches[1:]), default=float("inf"))
    if margin >= 0.055 and attachment_ok(channels):
        return dest
    # For lower absolute scores require a larger margin, three independent
    # channel wins and no substantial disagreement from the fourth channel.
    if (len(matches) > 1 and margin >= 0.08 and score >= 0.41
            and all(v is not None and v >= f for v, f in zip(channels, (0.50, 0.34, 0.38, 0.25)))):
        leads = [a - max((rival[k] for _, _, rival in matches[1:] if rival[k] is not None), default=-1)
                 for k, a in enumerate(channels)]
        if min(leads) >= -0.05 and sum(lead >= 0 for lead in leads) >= 3:
            return dest
    return None


def consolidate_fragments(groups, *, vectors=None, conflicts=None):
    """Recover small, expressive subclusters with competing-identity evidence."""
    groups = list(groups)
    while True:
        best = None
        cores = [g for g in groups if len(g.member_ids) >= 3]
        by_id = {g.cluster_id: g for g in cores}
        for fragment in cores:
            if len(fragment.member_ids) > 6 or any(v is None for v in fragment.centers):
                continue
            matches = ranked_matches(fragment.centers, (g for g in cores if g is not fragment))
            if not matches:
                continue
            score, parent_id, channels = matches[0]
            if any(v is None or v < f for v, f in zip(channels, (0.66, 0.49, 0.50, 0.40))):
                continue
            if score < 0.55 or (len(matches) > 1 and score - matches[1][0] < 0.04):
                continue
            parent = by_id[parent_id]
            if (has_core_conflict(fragment.core_ids, parent.core_ids, conflicts)
                    or distinct_fragment_voices(fragment, parent, vectors)):
                continue
            candidate = (score, fragment.cluster_id, parent_id)
            if best is None or candidate > best:
                best = candidate
        if best is None:
            return groups
        _, left_id, right_id = best
        pair = [g for g in groups if g.cluster_id in (left_id, right_id)]
        groups = [g for g in groups if g.cluster_id not in (left_id, right_id)]
        groups.append(pair[0].join(pair[1]))


def _shared_scores(left, right, weight_fn):
    # All candidates have both backbone scores. Specialists must be present on both sides.
    a = tuple(x if y is not None else None for x, y in zip(left, right))
    b = tuple(y if x is not None else None for x, y in zip(left, right))
    return weight_fn(a), weight_fn(b)


def _common_view_margin(cand_ch, rival_ch, weight_fn=affinity) -> float:
    if not _has_voice(cand_ch) or not _has_voice(rival_ch):
        return weight_fn(cand_ch) - weight_fn(rival_ch)
    candidate, rival = _shared_scores(cand_ch, rival_ch, weight_fn)
    return candidate - rival


def _outlier_matches(vector, own, competitors, *, weight_fn=affinity):
    """Score each rival against the probe's own group, retaining its full view mask."""
    matches = []
    for other in competitors:
        channels = similarities(vector, other.centers)
        if not _has_voice(channels):
            continue
        score, own_score = _shared_scores(channels, own, weight_fn)
        matches.append((score, other.cluster_id, channels, own_score))
    return sorted(matches, key=lambda row: (-row[0], row[1]))


def _outlier_destination(own, matches, *, weight_fn=affinity):
    """Only one candidate can beat every rival on their respective shared views."""
    for score, cid, channels, own_score in matches:
        if (score - own_score < 0.055 or not attachment_ok(channels, weight_fn=weight_fn)
                or any(a < b - 0.10 for a, b in zip(channels, own) if a is not None and b is not None)):
            continue
        for _, rival_id, rival, _ in matches:
            if rival_id == cid:
                continue
            a, b = _shared_scores(channels, rival, weight_fn)
            if a - b < 0.055:
                break
        else:
            return cid
    return None


def reassign_outliers(groups, vectors, major, loose):
    """Evaluate a frozen snapshot. A probe never contributes to its own centroid."""
    if not major:
        return groups
    major_ids = {g.cluster_id for g in major}
    core_ids_by_cid = {g.cluster_id: g.core_ids for g in groups}
    members = {g.cluster_id: [] for g in groups}
    for g in groups:
        if g.cluster_id not in major_ids:
            members[g.cluster_id].extend(g.member_ids)
            continue
        for i in g.member_ids:
            v = _usable_views(vectors[i])
            if len(g.member_ids) == 1:
                members[g.cluster_id].append(i)
                continue
            own = similarities(v, g.leave_one_out(v))
            if not _has_voice(own):
                members[g.cluster_id].append(i)
                continue
            alt = _outlier_matches(v, own, (other for other in major if other is not g))
            dest = _outlier_destination(own, alt)
            if dest is not None:
                members[dest].append(i)
                continue
            if loose is not None and len(g.member_ids) >= 3 and not attachment_ok(own):
                isolated_floor = 0.34 if own[2] is not None and own[3] is not None else 0.43
                if alt:
                    score, _, _, own_score = alt[0]
                    ambiguous = own_score - score < 0.04
                else:
                    ambiguous = affinity(own) < isolated_floor
                if ambiguous:
                    loose.append(i)
                    continue
            members[g.cluster_id].append(i)
    rebuilt = []
    for cid, ids in members.items():
        if ids:
            group = _DiscoveryGroup.from_members(cid, ids, vectors)
            group.core_ids = core_ids_by_cid[cid]
            rebuilt.append(group)
    return rebuilt


def major_support(count, seconds, adaptive, min_turns, min_seconds):
    if adaptive <= 0:
        return count >= min_turns or seconds >= min_seconds
    return ((count >= 3 and seconds >= 5.0 * adaptive)
            or (count >= 2 and seconds >= 7.5 * adaptive)
            or (count == 1 and adaptive < 1 and seconds >= 2.5 / (1 - adaptive)))


def seed_indexes(spans, scores):
    return tuple(sorted(range(len(spans)), key=lambda i: (
        1.5 <= spans[i].duration <= 6.0, scores[i], min(spans[i].duration, 6.0)
    ), reverse=True)[:3])


@dataclass
class LocalEpisodeCluster:
    episode_index: int
    local_cluster_id: int
    member_keys: list[object]
    member_vectors: list[tuple]
    member_durations: list[float]
    centers: tuple
    total_seconds: float
    turn_count: int
    conflict_cluster_ids: frozenset[int] = frozenset()


@dataclass
class GlobalSpeakerGroup:
    speaker_label: str
    is_minor: bool
    centers: tuple
    means: tuple
    episode_indexes: set[int]
    episode_turn_counts: dict[int, int]
    episode_seconds: dict[int, float]
    local_cluster_refs: list[tuple[int, int]]
    member_keys: list[object]
    member_vectors: list[tuple]
    member_durations: list[float]
    exemplars: list[tuple]
    total_seconds: float
    turn_count: int
    excluded_turn_keys: frozenset[object] = frozenset()


def _four_views(channels):
    return channels[2] is not None and channels[3] is not None


def _meets_floors(channels, floors):
    return _has_voice(channels) and all(
        value is None or value >= floor for value, floor in zip(channels, floors)
    )


class _ViewBatch:
    """Score many turns at once, preserving affinity's per-pair view weights."""

    def __init__(self, vectors):
        self.size = len(vectors)
        masks = {}
        for i, row in enumerate(vectors):
            if _has_voice(row):
                masks.setdefault((row[2] is not None, row[3] is not None), []).append(i)
        self.blocks = []
        for ids in masks.values():
            columns = zip(*(vectors[i] for i in ids))
            matrices = tuple(np.stack(col) if col[0] is not None else None for col in columns)
            self.blocks.append((ids, matrices))

    def scores(self, query):
        scores = np.full(self.size, -np.inf)
        if _has_voice(query):
            for ids, matrices in self.blocks:
                channels = tuple(
                    np.einsum("ij,j->i", matrix, v) if matrix is not None and v is not None else None
                    for matrix, v in zip(matrices, query)
                )
                scores[ids] = affinity(channels)
        return scores


def _exemplar_indexes(vectors, durations, center, limit, episodes=None):
    batch = _ViewBatch(vectors)
    centrality = batch.scores(center)
    eligible = centrality >= 0.35
    long_enough = np.asarray(durations) >= 1.2
    unseen = np.ones(len(vectors), dtype=bool)
    nearest = np.full(len(vectors), -np.inf)
    selected = []
    while len(selected) < limit and eligible.any():
        pool = eligible & long_enough
        if not pool.any():
            pool = eligible.copy()
        if episodes is not None and (pool & unseen).any():
            pool &= unseen
        # First take the most typical turn, then minimize similarity to the
        # nearest selected voice. Equal scores follow stable episode/turn order.
        rank = -nearest if selected else centrality
        i = int(np.argmax(np.where(pool, rank, -np.inf)))
        selected.append(i)
        eligible[i] = False
        if episodes is not None:
            unseen &= episodes != episodes[i]
        if len(selected) < limit:
            np.maximum(nearest, batch.scores(vectors[i]), out=nearest)
    return selected


def select_diverse_exemplars(
    vectors: Sequence[tuple], durations: Sequence[float], max_exemplars: int = 8,
) -> list[tuple]:
    """Select representative voices, preferring long turns and excluding outliers."""
    if len(vectors) != len(durations):
        raise ValueError("Each exemplar candidate needs a duration")
    if not len(vectors) or max_exemplars <= 0:
        return []
    rows = [_usable_views(v) for v in vectors]
    center = _DiscoveryGroup.from_members(0, range(len(rows)), rows).centers
    return [vectors[i] for i in _exemplar_indexes(rows, durations, center, max_exemplars)]


def _cross_episode_distinct(left, right, views):
    # Allow more drift between episodes than between two roles in the same episode.
    return are_distinct_identities(left, right, views, g_floor=0.095, dt_floor=2.5, loo_floor=0.94)


@dataclass
class _GlobalCluster:
    """Supply the agglomerate protocol while keeping support per episode."""
    voice: _DiscoveryGroup
    counts: dict[int, int]
    seconds: dict[int, float]
    refs: list[tuple[int, int]]
    sub_centers: list[tuple]
    ep_sums: dict[int, tuple]
    ep_counts: dict[int, tuple]
    core_ids: frozenset[int] = frozenset()
    ep_member_ids: dict[int, list[int]] = field(default_factory=dict)
    # Shared by all nodes of this graph. Neither is copied on a merge.
    views: Sequence[tuple] | None = field(default=None, repr=False)
    global_conflicts: set[tuple[int, int]] | None = field(default=None, repr=False)
    _ep_voice_cache: dict[int, _DiscoveryGroup] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not self.ep_member_ids and len(self.counts) == 1:
            self.ep_member_ids = {next(iter(self.counts)): self.voice.member_ids}

    @property
    def cluster_id(self):
        return self.voice.cluster_id

    @property
    def turn_count(self):
        return sum(self.counts.values())

    @property
    def total_seconds(self):
        return sum(self.seconds.values())

    def established_in(self, ep):
        return self.counts.get(ep, 0) >= 3 and self.seconds.get(ep, 0.0) >= 5.0

    def ep_center(self, ep):
        return tuple(unit(v) if n else None for v, n in zip(self.ep_sums[ep], self.ep_counts[ep]))

    def ep_voice(self, ep):
        if ep not in self.ep_member_ids:
            return None
        if ep not in self._ep_voice_cache:
            self._ep_voice_cache[ep] = _DiscoveryGroup.from_sums(
                self.cluster_id, self.ep_member_ids[ep], self.ep_sums[ep], self.ep_counts[ep])
        return self._ep_voice_cache[ep]

    def join(self, other):
        counts, seconds = self.counts.copy(), self.seconds.copy()
        ep_sums = self.ep_sums | other.ep_sums
        ep_counts = self.ep_counts | other.ep_counts
        ep_member_ids = self.ep_member_ids | other.ep_member_ids
        for ep, n in other.counts.items():
            if ep in self.counts:
                ep_sums[ep] = _add_views(self.ep_sums[ep], other.ep_sums[ep])
                ep_counts[ep] = _add_views(self.ep_counts[ep], other.ep_counts[ep])
                if ep in self.ep_member_ids and ep in other.ep_member_ids:
                    ep_member_ids[ep] = sorted(self.ep_member_ids[ep] + other.ep_member_ids[ep])
                else:
                    # A partial list would compare probes against the wrong population.
                    ep_member_ids.pop(ep, None)
            counts[ep] = counts.get(ep, 0) + n
            seconds[ep] = seconds.get(ep, 0.0) + other.seconds[ep]
        return _GlobalCluster(self.voice.join(other.voice), counts, seconds, self.refs + other.refs,
                              self.sub_centers + other.sub_centers, ep_sums, ep_counts,
                              core_ids=self.core_ids | other.core_ids, ep_member_ids=ep_member_ids,
                              views=self.views if self.views is not None else other.views,
                              global_conflicts=(self.global_conflicts if self.global_conflicts is not None
                                                else other.global_conflicts))

    def merge_score(self, other, *, anchor=False):
        if has_core_conflict(self.core_ids, other.core_ids, self.global_conflicts):
            return None
        channels = similarities(self.voice.centers, other.voice.centers)
        if not _has_voice(channels):
            return None
        four = _four_views(channels)
        score = affinity(channels)
        shared = self.counts.keys() & other.counts.keys()
        competing_eps = [ep for ep in shared if self.established_in(ep) and other.established_in(ep)]
        if competing_eps:
            floors = (0.55, 0.50, 0.69, 0.51) if four else (0.82, 0.77, 0.64, 0.51)
            if score < (0.68 if four else 0.79) or not _meets_floors(channels, floors):
                return None
            # Pooled centers can hide a clear identity conflict in a single episode.
            for ep in competing_eps:
                ep_ch = similarities(self.ep_center(ep), other.ep_center(ep))
                ep_four = _four_views(ep_ch)
                ep_floors = (0.55, 0.48, 0.62, 0.46) if ep_four else (0.78, 0.72, 0.58, 0.46)
                if not _meets_floors(ep_ch, ep_floors) or affinity(ep_ch) < (0.65 if ep_four else 0.76):
                    return None
        elif four:
            if score < 0.59:
                return None
            if not _meets_floors(channels, (0.48, 0.40, 0.55, 0.36)):
                # A small sample may have one weak view if the other three agree.
                if (score < 0.62 or min(self.turn_count, other.turn_count) > 10
                        or not _meets_floors(channels, (0.45, 0.38, 0.46, 0.32))
                        or sum(v >= f for v, f in zip(channels, (0.52, 0.44, 0.52, 0.38))) < 3):
                    return None
        elif score < 0.62 or not _meets_floors(channels, (0.56, 0.48, 0.48, 0.35)):
            return None

        if len(self.sub_centers) + len(other.sub_centers) >= 3:
            # Give each local voice one vote, independent of its turn count and dispersion.
            pair_affs = [affinity(similarities(ca, cb))
                         for ca in self.sub_centers for cb in other.sub_centers]
            if competing_eps:
                if np.mean(pair_affs) < (0.58 if four else 0.68):
                    return None
            elif (np.mean(pair_affs) < (0.58 if four else 0.62)
                  or np.quantile(pair_affs, 0.25) < (0.52 if four else 0.56)):
                return None
        if competing_eps:
            if are_distinct_identities(self.voice, other.voice, self.views):
                return None
            for ep in competing_eps:
                if (ep in self.ep_member_ids and ep in other.ep_member_ids
                        and are_distinct_identities(self.ep_voice(ep), other.ep_voice(ep), self.views)):
                    return None
        elif _cross_episode_distinct(self.voice, other.voice, self.views):
            return None
        return score


def _group_exemplars(group, views, turns):
    ids = group.voice.member_ids
    selected = _exemplar_indexes(
        [views[i] for i in ids], [turns[i][2] for i in ids], group.voice.centers,
        8, np.asarray([turns[i][3] for i in ids]),
    )
    return [ids[i] for i in selected]


def _support_batch(group, views, turns):
    ids = group.voice.member_ids
    if len(ids) > 256:
        # Preserve rare voice modes in addition to a time-ordered sample.
        representatives = _group_exemplars(group, views, turns)
        kept = set(representatives)
        rest = [i for i in ids if i not in kept]
        indexes = np.linspace(0, len(rest) - 1, 256 - len(kept), dtype=int)
        ids = representatives + [rest[i] for i in indexes]
    return _ViewBatch([views[i] for i in ids])


def _channel_leads(channels, rivals):
    # A different rival may be the strongest competitor in each view.
    return [
        value - max((other[k] for other in rivals if other[k] is not None), default=-1.0)
        for k, value in enumerate(channels) if value is not None
    ]


def _fragment_compatible(fragment, target):
    for ep, count in fragment.counts.items():
        if count < 3 or target.counts.get(ep, 0) < 3:
            continue
        ep_ch = similarities(fragment.ep_center(ep), target.ep_center(ep))
        if not _meets_floors(ep_ch, (0.55, 0.44, 0.35, 0.22)):
            return False
    return True


def _same_episode_target(fragment, target):
    return any(target.established_in(ep) for ep in fragment.counts)


def _fragment_identity_blocked(fragment, target, views, global_conflicts):
    if has_core_conflict(fragment.core_ids, target.core_ids, global_conflicts):
        return True
    # Small local pieces may only become a competing core after the initial freeze.
    for ep in fragment.counts.keys() & target.counts.keys():
        if (fragment.counts[ep] >= 3 and target.established_in(ep)
                and ep in fragment.ep_member_ids and ep in target.ep_member_ids
                and distinct_fragment_voices(fragment.ep_voice(ep), target.ep_voice(ep), views)):
            return True
    if _same_episode_target(fragment, target):
        return distinct_fragment_voices(fragment.voice, target.voice, views)
    return _cross_episode_distinct(fragment.voice, target.voice, views)


def _regular_fragment_destination(fragment, ranked, targets, views=None, global_conflicts=None):
    score, dest, channels, topk = ranked[0]
    margin = score - ranked[1][0] if len(ranked) > 1 else float("inf")
    target = targets[dest]
    conflict = _same_episode_target(fragment, target)
    if margin < (0.075 if conflict else 0.055) or (conflict and topk < 0.64):
        return None
    if _four_views(channels):
        if (not _meets_floors(channels, (0.42, 0.36, 0.30, 0.18))
                or affinity(channels) < 0.48 or topk < 0.58):
            return None
    elif not _meets_floors(channels, (0.62, 0.54)) or affinity(channels) < 0.60 or topk < 0.66:
        return None
    leads = _channel_leads(channels, [m[2] for m in ranked[1:]])
    if min(leads) < -0.06 or sum(v > 0 for v in leads) < min(3, len(leads)):
        return None
    if not _fragment_compatible(fragment, target) or _fragment_identity_blocked(
            fragment, target, views, global_conflicts):
        return None
    return score, dest


def _expr_score(ch):
    return 0.34 * ch[0] + 0.26 * ch[1] + 0.22 * ch[2] + 0.18 * ch[3]


def _dual_score(ch):
    return 0.55 * ch[0] + 0.45 * ch[1]


def _fragment_destination(fragment, matches, targets, views=None, global_conflicts=None):
    # Even an incompatible destination contests the margin and per-view leads.
    ranked = sorted(matches.values(), key=lambda m: (-m[0], m[1]))
    if not ranked:
        return None
    regular = _regular_fragment_destination(fragment, ranked, targets, views, global_conflicts)
    if regular is not None:
        return regular

    # Expressive delivery can depress the style views and individual turn scores.
    expressive = sorted(
        ((_expr_score(ch), dest, ch, topk) for _, dest, ch, topk in ranked if _four_views(ch)),
        key=lambda m: (-m[0], m[1]),
    )
    if not expressive:
        return None
    best_expr, dest_b, ch_b, topk = expressive[0]
    if (not _meets_floors(ch_b, (0.68, 0.58, 0.46, 0.28)) or best_expr < 0.57
            or (len(expressive) > 1 and best_expr - expressive[1][0] < 0.045)):
        return None

    # Even rivals missing a style view can contest either acoustic channel.
    rivals = [ch for _, dest, ch, _ in ranked if dest != dest_b]
    if rivals and (_dual_score(ch_b) - max(map(_dual_score, rivals)) < 0.080
                   or min(_channel_leads(ch_b[:2], rivals)) < 0.050):
        return None
    target = targets[dest_b]
    min_topk = 0.56 if _same_episode_target(fragment, target) else 0.48
    if topk < min_topk:
        return None
    top_score, top_dest, _, _ = ranked[0]
    if (top_dest != dest_b and top_score - matches[dest_b][0] >= 0.05
            and (_fragment_identity_blocked(fragment, targets[top_dest], views, global_conflicts)
                 or not _fragment_compatible(fragment, targets[top_dest]))):
        return None
    if not _fragment_compatible(fragment, target) or _fragment_identity_blocked(
            fragment, target, views, global_conflicts):
        return None
    return best_expr, dest_b


def _recover_global_fragments(groups, views, turns, global_conflicts=None):
    targets, fragments, others = [], {}, []
    for g in groups:
        if g.turn_count <= 6 and (len(g.counts) == 1 or g.total_seconds <= 12.0):
            fragments[g.cluster_id] = g
        elif g.turn_count >= 12 or (len(g.counts) >= 2 and g.total_seconds > 12.0):
            targets.append(g)
        else:
            others.append(g)
    if not targets or not fragments:
        return groups
    matches = {i: {} for i in fragments}

    def refresh(dest):
        target = targets[dest]
        batch = _support_batch(target, views, turns)
        for i, fragment in fragments.items():
            matches[i].pop(dest, None)
            center = fragment.voice.centers
            channels = similarities(center, target.voice.centers)
            if not _has_voice(channels):
                continue
            scores = batch.scores(center)
            scores = scores[np.isfinite(scores)]
            if not scores.size:
                continue
            k = min(3, scores.size)
            topk = float(np.partition(scores, -k)[-k:].mean())
            blended = 0.55 * affinity(channels) + 0.45 * topk
            matches[i][dest] = (blended, dest, channels, topk)

    for dest in range(len(targets)):
        refresh(dest)
    while fragments:
        best = None
        for i, fragment in fragments.items():
            candidate = _fragment_destination(fragment, matches[i], targets, views, global_conflicts)
            if candidate is not None:
                score, dest = candidate
                if best is None or score > best[0]:
                    best = score, i, dest
        if best is None:
            break
        _, i, dest = best
        targets[dest] = targets[dest].join(fragments.pop(i))
        del matches[i]
        # Only this target changed. Its new score may also disqualify matches
        # to other targets by narrowing a margin or winning a channel.
        if fragments:
            refresh(dest)
    return sorted([*targets, *others, *fragments.values()], key=lambda g: g.cluster_id)


def consolidate_global_clusters(
    local_clusters: Sequence[LocalEpisodeCluster],
    *,
    target_count: int,
    single_ep_min_turns: int = 6,
    single_ep_min_seconds: float = 12.0,
) -> tuple[list[GlobalSpeakerGroup], list[tuple[object, tuple, float, int]]]:
    """Merge the episode graph, recover expressive fragments and label supported roles."""
    turns, views, groups = [], [], []
    global_conflicts = set()
    established = {}
    local_to_core = {}
    # Internal integer indexes preserve opaque handles and never compare them.
    ordered = sorted(local_clusters, key=lambda c: (c.episode_index, c.local_cluster_id))
    for local in ordered:
        n = len(local.member_vectors)
        if len(local.member_keys) != n or len(local.member_durations) != n:
            raise ValueError("Local cluster keys, vectors and durations must align")
        if n == 0:
            continue
        ep = local.episode_index
        start = len(turns)
        turns.extend((key, vec, duration, ep) for key, vec, duration in zip(
            local.member_keys, local.member_vectors, local.member_durations))
        views.extend(_usable_views(v) for v in local.member_vectors)
        voice = _DiscoveryGroup.from_members(len(groups), range(start, start + n), views)
        voice.centers = _usable_views(local.centers)
        group = _GlobalCluster(voice, {ep: local.turn_count}, {ep: local.total_seconds},
                               [(ep, local.local_cluster_id)], [voice.centers],
                               {ep: voice.sums}, {ep: voice.counts}, core_ids=frozenset({voice.cluster_id}),
                               views=views, global_conflicts=global_conflicts)
        groups.append(group)
        if target_count >= 2:
            local_to_core[ep, local.local_cluster_id] = voice.cluster_id
            if group.established_in(ep):
                established.setdefault(ep, []).append(voice)

    if target_count >= 2:
        # Loose turns or CED filtering may already have diluted the original cores.
        for local in ordered:
            ep = local.episode_index
            core = local_to_core.get((ep, local.local_cluster_id))
            if core is None:
                continue
            for cid in local.conflict_cluster_ids:
                other = local_to_core.get((ep, cid))
                if other is not None and other != core:
                    global_conflicts.add((min(core, other), max(core, other)))
        # IDs are unique across episodes and survive pooling on either side.
        for voices in established.values():
            _, conflicts = build_core_conflicts(voices, views)
            global_conflicts.update(conflicts)
        groups = agglomerate(groups)
        groups = _recover_global_fragments(groups, views, turns, global_conflicts)

    formal_groups, demoted_groups = [], []
    for group in groups:
        if (target_count >= 2 and len(group.counts) == 1 and group.turn_count < single_ep_min_turns
                and group.total_seconds < single_ep_min_seconds):
            demoted_groups.append(group)
        else:
            formal_groups.append(group)

    demoted = [turns[i] for group in demoted_groups for i in group.voice.member_ids]
    formal = []
    for group in formal_groups:
        ids = group.voice.member_ids
        # Preserve compatibility and identity vetoes (including frozen core
        # conflicts) when demotion strips the fragment's group metadata.
        excluded = frozenset(turns[i][0] for dg in demoted_groups
                             if not _fragment_compatible(dg, group)
                             or _fragment_identity_blocked(dg, group, views, global_conflicts)
                             for i in dg.voice.member_ids)
        formal.append(GlobalSpeakerGroup(
            speaker_label="", is_minor=False, centers=group.voice.centers, means=group.voice.means,
            episode_indexes=set(group.counts), episode_turn_counts=group.counts,
            episode_seconds=group.seconds, local_cluster_refs=sorted(group.refs),
            member_keys=[turns[i][0] for i in ids], member_vectors=[turns[i][1] for i in ids],
            member_durations=[turns[i][2] for i in ids],
            exemplars=[turns[i][1] for i in _group_exemplars(group, views, turns)],
            total_seconds=group.total_seconds, turn_count=group.turn_count,
            excluded_turn_keys=excluded,
        ))
    formal.sort(key=lambda g: (-g.total_seconds, -len(g.episode_indexes), -g.turn_count))
    for i, group in enumerate(formal, 1):
        group.speaker_label = f"speaker_{i:02d}"
    return formal, demoted


def recover_minor_turns_globally(
    minor_turns: Sequence[tuple[object, tuple, float, int]],
    global_speakers: Sequence[GlobalSpeakerGroup],
) -> tuple[dict[object, tuple[str, float]], list[object]]:
    """Recover individual turns against frozen formal centers, without self-reinforcement."""
    speakers = [(g.speaker_label, _usable_views(g.centers)) for g in global_speakers if not g.is_minor]
    if not speakers:
        return {}, [key for key, _, _, _ in minor_turns]
    excluded_by_label = {g.speaker_label: g.excluded_turn_keys for g in global_speakers
                         if not g.is_minor and g.excluded_turn_keys}

    recovered, remaining = {}, []
    for key, vector, duration, _ in minor_turns:
        row = _usable_views(vector)
        matches = []
        for label, center in speakers:
            channels = similarities(row, center)
            if _has_voice(channels):
                matches.append((affinity(channels), label, channels))
        if not matches:
            remaining.append(key)
            continue
        matches.sort(key=lambda m: -m[0])
        score, label, channels = matches[0]
        margin = min((_common_view_margin(channels, rival[2]) for rival in matches[1:]), default=float("inf"))
        # An excluded rival must still contest the margin. Never promote a runner-up.
        if key in excluded_by_label.get(label, ()):
            remaining.append(key)
            continue
        if duration < 1.2:
            accept = (attachment_ok(channels) and margin >= 0.08
                      and score >= (0.50 if _four_views(channels) else 0.60))
        else:
            accept = margin >= 0.055 and attachment_ok(channels)
            if (not accept and len(matches) > 1 and margin >= 0.08 and score >= 0.42
                    and _four_views(channels) and _meets_floors(channels, (0.50, 0.34, 0.38, 0.25))):
                leads = _channel_leads(channels, [m[2] for m in matches[1:]])
                accept = min(leads) >= -0.05 and sum(v >= 0 for v in leads) >= 3
        if accept:
            recovered[key] = (label, float(channels[0]))
        else:
            remaining.append(key)
    return recovered, remaining

