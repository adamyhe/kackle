"""Numerical routines for correcting kmer artifacts.

These functions are compiled with numba and deliberately avoid pandas, Python
objects, and file I/O. They operate only on NumPy arrays prepared by the CLI and
backend layers.
"""

import math

import numpy as np
from numba import njit, prange
from numba.core import config as numba_config

# Random draws in the correction kernels are keyed: each is a function of a
# key (derived from the seed, chromosome, strand and pass; see
# ``kackle.correction.draw_key``), an absolute chromosome position and a
# counter, so the output doesn't depend on threads, chunks or workers.
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)


if numba_config.DISABLE_JIT:
    # NumPy scalars warn when uint64 arithmetic wraps; numba's don't. Wrap
    # explicitly so that un-jitted runs (scripts/compare_versions exact mode)
    # give the same draws without warnings.
    def _mul64(a, b):
        return np.uint64((int(a) * int(b)) & 0xFFFFFFFFFFFFFFFF)

    def _add64(a, b):
        return np.uint64((int(a) + int(b)) & 0xFFFFFFFFFFFFFFFF)

else:

    @njit(cache=True, inline="always")
    def _mul64(a, b):
        return a * b

    @njit(cache=True, inline="always")
    def _add64(a, b):
        return a + b


@njit(cache=True, inline="always")
def _mix64(z):
    """The splitmix64 finalizer."""
    z = _mul64(z ^ (z >> np.uint64(30)), _MIX1)
    z = _mul64(z ^ (z >> np.uint64(27)), _MIX2)
    return z ^ (z >> np.uint64(31))


@njit(cache=True, inline="always")
def keyed_uniform(key, position, counter):
    """A uniform draw in (0, 1) that depends only on its arguments.

    ``(key, position)`` picks a splitmix64 stream and ``counter`` the draw in it.
    """
    state = _mix64(np.uint64(key) ^ _mix64(_mul64(np.uint64(position), _GOLDEN)))
    z = _mix64(_add64(state, _mul64(np.uint64(counter + 1), _GOLDEN)))
    return (np.float64(z >> np.uint64(11)) + 0.5) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def keyed_poisson(mean, key, position):
    """A Poisson draw with mean ``mean`` from the stream at ``(key, position)``.

    Inversion below a mean of 10 (one uniform), and above it the transformed
    rejection (PTRS, Hörmann 1993) that NumPy's legacy generator uses.
    """
    if not mean > 0.0:
        return np.int64(0)
    if mean < 10.0:
        u = keyed_uniform(key, position, 0)
        p = math.exp(-mean)
        s = p
        k = 0
        while u > s and k < 1000:
            k += 1
            p *= mean / k
            s += p
        return np.int64(k)
    slam = math.sqrt(mean)
    loglam = math.log(mean)
    b = 0.931 + 2.53 * slam
    a = -0.059 + 0.02483 * b
    invalpha = 1.1239 + 1.1328 / (b - 3.4)
    vr = 0.9277 - 3.6224 / (b - 2.0)
    c = 0
    while True:
        u = keyed_uniform(key, position, c) - 0.5
        v = keyed_uniform(key, position, c + 1)
        c += 2
        us = 0.5 - abs(u)
        k = math.floor((2.0 * a / us + b) * u + mean + 0.43)
        if us >= 0.07 and v <= vr:
            return np.int64(k)
        if k < 0 or (us < 0.013 and v > us):
            continue
        if (
            math.log(v) + math.log(invalpha) - math.log(a / (us * us) + b)
            <= -mean + k * loglam - math.lgamma(k + 1.0)
        ):
            return np.int64(k)


@njit(cache=True)
def keyed_composition(total, width, key, position):
    """``total`` split into ``width`` nonnegative parts, uniformly at random.

    This is the Dirichlet-multinomial with all concentrations 1, which
    ``correct_kmers`` used to draw as ``multinomial(total, dirichlet(ones))``:
    stars and bars, with the ``width - 1`` bars placed among ``total + width -
    1`` slots by Floyd's sampling (one uniform per bar).
    """
    out = np.zeros(width, dtype=np.int64)
    if width <= 0:
        return out
    m = width - 1
    if m == 0:
        out[0] = total
        return out
    n = np.int64(total) + m
    bars = np.empty(m, dtype=np.int64)
    for i in range(m):
        j = n - m + i
        t = np.int64(keyed_uniform(key, position, i) * (j + 1))
        if t > j:
            t = j
        for q in range(i):
            if bars[q] == t:
                t = j
                break
        bars[i] = t
    bars.sort()
    prev = np.int64(-1)
    for i in range(m):
        out[i] = bars[i] - prev - 1
        prev = bars[i]
    out[m] = n - 1 - prev
    return out


@njit(cache=True)
def artifact_mask_serial(
    chromosome_signal_vector: np.array,
    starts: np.array,
    source: np.uint = 10,
    threshold: np.uint = 10,
    strand: str = "+",
    min_reads: np.int64 = 1,
) -> np.array:
    """Return a boolean mask of candidate starts that exceed local background.

    This serial implementation is primarily a correctness and performance
    baseline for the parallel kernel used by ``correct_kmers``.
    """
    pass_threshold = np.full(starts.shape[0], False)
    for i in range(len(starts)):
        start = starts[i]
        if start - source < 0 or start + source > len(chromosome_signal_vector):
            continue
        suspicious_signal_idx = start - 1 if strand == "+" else start
        suspicious_signal = chromosome_signal_vector[suspicious_signal_idx]
        neighborhood_sum = 0
        for j in range(start - source, start + source):
            neighborhood_sum += chromosome_signal_vector[j]
        suspicious_background = (neighborhood_sum - suspicious_signal) / (source * 2 - 1)
        if (
            suspicious_signal >= min_reads
            and suspicious_signal > threshold * suspicious_background
        ):
            pass_threshold[i] = True
    return pass_threshold


@njit(parallel=True, cache=True)
def artifact_mask_parallel(
    chromosome_signal_vector: np.array,
    starts: np.array,
    source: np.uint = 10,
    threshold: np.uint = 10,
    strand: str = "+",
    min_reads: np.int64 = 1,
) -> np.array:
    """Parallel artifact-threshold screen used by ``correct_kmers``."""
    pass_threshold = np.full(starts.shape[0], False)
    for i in prange(len(starts)):
        start = starts[i]
        if start - source < 0 or start + source > len(chromosome_signal_vector):
            continue
        suspicious_signal_idx = start - 1 if strand == "+" else start
        suspicious_signal = chromosome_signal_vector[suspicious_signal_idx]
        neighborhood_sum = 0
        for j in range(start - source, start + source):
            neighborhood_sum += chromosome_signal_vector[j]
        suspicious_background = (neighborhood_sum - suspicious_signal) / (source * 2 - 1)
        if (
            suspicious_signal >= min_reads
            and suspicious_signal > threshold * suspicious_background
        ):
            pass_threshold[i] = True
    return pass_threshold


@njit(parallel=True, cache=True)
def resample_dirmult(
    arr: np.array, source: np.uint = 10, target: np.uint = 5
) -> np.array:
    """Resample the central target window using a Dirichlet-multinomial draw.

    The total count is drawn from the flanking source windows and redistributed
    across the target region. The input array is not modified.
    """
    arr_ = np.zeros(arr.shape)
    a = np.ones(target * 2)
    mid = arr.shape[-1] // 2
    for i in prange(arr.shape[0]):
        arr_[i] = arr[i]
        probs = np.random.dirichlet(a)
        z = np.random.multinomial(
            np.sum(arr[i, mid - source : mid - target])
            + np.sum(arr[i, mid + target : mid + source]),
            probs,
        )
        arr_[i, mid - target : mid + target] = z
    return arr_


@njit(parallel=True, cache=True)
def resample_empirical(
    arr: np.array, source: np.uint = 50, target: np.uint = 5
) -> np.array:
    """Resample the central target window from the local empirical background.

    This alternate strategy samples from the interquartile range of flanking
    source positions. It is retained for experimentation and is not currently
    used by ``correct_kmers``.
    """
    arr_ = np.zeros(arr.shape)
    mid = arr.shape[-1] // 2
    for i in prange(arr.shape[0]):
        arr_[i] = arr[i]
        empirical_dist = np.zeros(source * 2 - target * 2)
        empirical_dist[: empirical_dist.shape[0] // 2] = arr[
            i, mid - source : mid - target
        ]
        empirical_dist[empirical_dist.shape[0] // 2 :] = arr[
            i, mid + target : mid + source
        ]
        q1 = np.percentile(empirical_dist, 25)
        q3 = np.percentile(empirical_dist, 75)
        empirical_iqr = empirical_dist[(empirical_dist >= q1) & (empirical_dist <= q3)]
        z = np.random.choice(empirical_iqr, size=target * 2)
        arr_[i, mid - target : mid + target] = z
    return arr_


@njit(cache=True)
def _flagged_clusters(flagged_starts, link_distance):
    """Split sorted flagged anchors into clusters of mutually interfering sites.

    Consecutive anchors closer than ``link_distance`` belong to the same
    cluster. Returns an array of cluster boundaries into ``flagged_starts``:
    cluster ``c`` is ``flagged_starts[bounds[c] : bounds[c + 1]]``.
    """
    n = flagged_starts.shape[0]
    bounds = np.empty(n + 1, dtype=np.int64)
    n_clusters = 0
    if n == 0:
        bounds[0] = 0
        return bounds[:1]
    bounds[0] = 0
    for k in range(1, n):
        if flagged_starts[k] - flagged_starts[k - 1] >= link_distance:
            n_clusters += 1
            bounds[n_clusters] = k
    n_clusters += 1
    bounds[n_clusters] = n
    return bounds[: n_clusters + 1]


@njit(parallel=True, cache=True)
def correct_kmers(
    chromosome_signal_vector: np.array,
    starts: np.array,
    source: np.uint = 10,
    target: np.uint = 5,
    threshold: np.uint = 10,
    strand: str = "+",
    min_reads: np.int64 = 1,
    key=0,
    origin=0,
) -> np.array:
    """Correct suspicious kmer-centered signal spikes in a dense vector.

    1. Every candidate anchor is screened against the input vector: it is
       flagged when its artifact position exceeds ``threshold`` times the mean
       of the rest of its ``[anchor - source, anchor + source)`` neighborhood.
    2. Flagged anchors closer than ``source + target`` are merged into one
       cluster, because at that distance one site's flank would overlap
       another's target window (and closer than ``2 * target`` their target
       windows overlap outright).
    3. Each cluster is resampled once. Its target span is
       ``[first - target, last + target)`` and its flanks are the
       ``source - target`` bases just outside that span on each side, so
       neither can contain another cluster's spike. The span is redrawn with
       a Dirichlet-multinomial whose total is the flank sum scaled by
       ``span_width / flank_width``, with ``flank_width = 2 * (source -
       target)``, so the span gets the flanks' per-base level. With
       ``source <= target`` there are no flank bases and the span is zeroed.

    Draws are keyed (``keyed_composition``) by ``key`` and the cluster's first
    anchor plus ``origin``, the vector's start on its chromosome.

    With the defaults (``source = 2 * target``) an isolated flagged site's
    total is exactly its flank sum, as in earlier releases. Clusters are disjoint, so the parallel
    resampling has no write races, and only target spans are modified.
    """
    out_vec = chromosome_signal_vector.copy()
    if starts.shape[0] == 0:
        return out_vec

    flagged = artifact_mask_parallel(
        chromosome_signal_vector, starts, source, threshold, strand, min_reads
    )
    flagged_starts = np.sort(starts[flagged].astype(np.int64))
    if flagged_starts.shape[0] == 0:
        return out_vec
    bounds = _flagged_clusters(flagged_starts, source + target)

    for c in prange(bounds.shape[0] - 1):
        start = flagged_starts[bounds[c]]
        last = flagged_starts[bounds[c + 1] - 1]
        span_lo = start - target
        span_hi = last + target
        flank_sum = 0
        for j in range(start - source, span_lo):
            flank_sum += chromosome_signal_vector[j]
        for j in range(span_hi, last + source):
            flank_sum += chromosome_signal_vector[j]
        width = span_hi - span_lo
        # The flanks' per-base level times the span width, rounded half up.
        flank_width = 2 * (source - target)
        total = (
            (flank_sum * width + flank_width // 2) // flank_width if flank_width > 0 else 0
        )
        resampled = keyed_composition(total, width, key, start + origin)
        for j in range(width):
            out_vec[span_lo + j] = resampled[j]
    return out_vec


@njit(parallel=True, cache=True)
def correct_artifact_bases(
    chromosome_signal_vector: np.array,
    starts: np.array,
    source: np.uint = 10,
    threshold: np.uint = 10,
    strand: str = "+",
    min_reads: np.int64 = 1,
    key=0,
    origin=0,
) -> np.array:
    """Redraw only the artifact base of each flagged site.

    Screening is the same as in ``correct_kmers``. For each flagged anchor,
    the strand-appropriate artifact base (plus: ``anchor - 1``; minus:
    ``anchor``) is replaced with a Poisson draw whose mean is the mean of the
    rest of its ``[anchor - source, anchor + source)`` neighborhood, leaving
    out the artifact bases of other flagged sites. Every other base keeps
    its input value, so natural structure around the motif is untouched.
    Each flagged site writes only its own artifact base and reads only the
    input vector, so the parallel loop has no races. Draws are keyed
    (``keyed_poisson``) by ``key`` and the artifact base's position plus
    ``origin``, the vector's start on its chromosome.
    """
    out_vec = chromosome_signal_vector.copy()
    if starts.shape[0] == 0:
        return out_vec
    flagged = artifact_mask_parallel(
        chromosome_signal_vector, starts, source, threshold, strand, min_reads
    )
    offset = 1 if strand == "+" else 0
    art = np.sort(starts[flagged].astype(np.int64)) - offset
    n = art.shape[0]
    for i in prange(n):
        idx = art[i]
        anchor = idx + offset
        lo = anchor - source
        hi = anchor + source
        total = 0
        count = 0
        k_lo = np.searchsorted(art, lo)
        k = k_lo
        for j in range(lo, hi):
            # Skip this and other flagged sites' artifact bases.
            while k < n and art[k] < j:
                k += 1
            if k < n and art[k] == j:
                continue
            total += chromosome_signal_vector[j]
            count += 1
        mean = total / count if count > 0 else 0.0
        out_vec[idx] = keyed_poisson(mean, key, idx + origin)
    return out_vec


@njit(parallel=True, cache=True)
def correct_adapter_sites(
    chromosome_signal_vector: np.array,
    starts: np.array,
    thresholds: np.array,
    source: np.uint = 10,
    strand: str = "+",
    min_reads=None,
    key=0,
    origin=0,
) -> np.array:
    """Screen and correct all adapter look-alike sites of one strand in one pass.

    Each anchor's artifact base (plus: ``anchor - 1``; minus: ``anchor``) is
    compared with the mean of its ``[anchor - source, anchor + source)``
    neighborhood in two stages, both on the input signal:

    1. a plain screen: the background is the rest of the neighborhood, and a
       site is flagged when its artifact base exceeds ``thresholds[i]`` times
       that mean;
    2. a rescreen whose background also leaves out the artifact bases of the
       sites flagged in stage 1, so a nearby spike no longer hides a site.
       Candidates that stage 1 did not flag stay in the background.

    A site flagged in either stage has its artifact base replaced with a
    Poisson draw with the stage-2 mean. Every other base keeps its input value.
    Each site writes only its own artifact base and reads only the input, so
    the result does not depend on site order and the loops have no races.
    ``starts`` must not repeat an anchor. ``min_reads``, if given, is a
    per-site int64 array: in both stages a site is flagged only if its
    artifact base also has at least ``min_reads[i]`` reads. Draws are keyed
    as in ``correct_artifact_bases``.
    """
    out_vec = chromosome_signal_vector.copy()
    n = starts.shape[0]
    if n == 0:
        return out_vec
    length = chromosome_signal_vector.shape[0]
    offset = 1 if strand == "+" else 0
    # Stage 1: plain screen.
    flag1 = np.zeros(n, dtype=np.bool_)
    for i in prange(n):
        anchor = np.int64(starts[i])
        idx = anchor - offset
        lo = anchor - source
        hi = anchor + source
        if lo < 0 or hi > length:
            continue
        total = 0.0
        for j in range(lo, hi):
            total += chromosome_signal_vector[j]
        mean = (total - chromosome_signal_vector[idx]) / (hi - lo - 1)
        need = 1 if min_reads is None else min_reads[i]
        if (
            chromosome_signal_vector[idx] >= need
            and chromosome_signal_vector[idx] > thresholds[i] * mean
        ):
            flag1[i] = True
    art = np.sort(starts[flag1].astype(np.int64)) - offset
    m = art.shape[0]
    # Stage 2: rescreen without stage-1 flagged artifact bases.
    for i in prange(n):
        anchor = np.int64(starts[i])
        idx = anchor - offset
        lo = anchor - source
        hi = anchor + source
        if lo < 0 or hi > length:
            continue
        total = 0.0
        count = 0
        k = np.searchsorted(art, lo)
        for j in range(lo, hi):
            while k < m and art[k] < j:
                k += 1
            if j == idx or (k < m and art[k] == j):
                continue
            total += chromosome_signal_vector[j]
            count += 1
        if count == 0:
            continue
        mean = total / count
        need = 1 if min_reads is None else min_reads[i]
        if flag1[i] or (
            chromosome_signal_vector[idx] >= need
            and chromosome_signal_vector[idx] > thresholds[i] * mean
        ):
            out_vec[idx] = keyed_poisson(mean, key, idx + origin)
    return out_vec


@njit(parallel=True, cache=True)
def adapter_match_lengths(sequence, adapter, min_match, skip=0):
    """Adapter look-alike match lengths, by mismatch budget, at every window start.

    ``sequence`` and ``adapter`` are IUPAC bitmasks (A=1, C=2, G=4, T=8; 0 for
    anything that is not A/C/G/T in the sequence), so a base matches when the
    masks share a bit. ``min_match[m]`` is the shortest prefix of the adapter
    that makes a candidate when it contains ``m`` mismatches; its length minus
    one is the most mismatches allowed. Returns an int8 array of shape
    ``(n_windows, len(min_match))`` over window starts ``p`` in
    ``[0, len(sequence) - len(adapter)]``: entry ``[p, m]`` is the length of
    the longest adapter prefix (ending on a match) with at most ``m``
    mismatches, so column 0 is the exact-match length. A row is all 0 when the
    window is not a candidate.

    This is the plain reference; the pipeline uses :func:`adapter_candidates`.

    The first ``skip`` adapter bases (leading ``N``s such as a UMI) are part
    of the window but are not compared and don't count toward any length:
    lengths and ``min_match`` are measured from adapter base ``skip``.
    """
    n = sequence.shape[0]
    k_len = adapter.shape[0]
    max_mm = min_match.shape[0] - 1
    n_windows = n - k_len + 1
    if n_windows < 0:
        n_windows = 0
    lengths = np.zeros((n_windows, max_mm + 1), dtype=np.int8)
    for p in prange(n_windows):
        mm = 0
        candidate = False
        for k in range(skip, k_len):
            if sequence[p + k] & adapter[k]:
                # Longest prefix ending on a match with exactly ``mm`` so far;
                # fill every budget >= mm (later matches are longer).
                for m in range(mm, max_mm + 1):
                    lengths[p, m] = k + 1 - skip
                if k + 1 - skip >= min_match[mm]:
                    candidate = True
            else:
                mm += 1
                if mm > max_mm:
                    break
        if not candidate:
            for m in range(max_mm + 1):
                lengths[p, m] = 0
    return lengths


_ADAPTER_CHUNK = 1 << 16


@njit(cache=True, inline="always")
def _adapter_maybe(sequence, adapter, min_match, skip, reverse, lo, width, maybe, mm):
    """Vectorized pre-check: ``maybe[i]`` is 0 where window ``lo + i`` can't be a candidate.

    A candidate has, for some budget ``m``, a prefix of at least
    ``min_match[m]`` bases with at most ``m`` mismatches, so its first
    ``min_match[m]`` compared bases hold at most ``m`` mismatches.
    """
    k_len = adapter.shape[0]
    n_budgets = min_match.shape[0]
    for i in range(width):
        mm[i] = 0
        maybe[i] = 0
    depth = min(min_match[n_budgets - 1], k_len - skip)
    for j in range(depth):
        k = skip + j
        a = adapter[k]
        off = lo + (k_len - 1 - k if reverse else k)
        column = sequence[off : off + width]
        for i in range(width):
            mm[i] += np.uint8((column[i] & a) == 0)
        for b in range(n_budgets):
            if min_match[b] == j + 1:
                bb = np.uint8(b)
                for i in range(width):
                    maybe[i] |= np.uint8(mm[i] <= bb)


@njit(cache=True, inline="always")
def _adapter_scan(sequence, adapter, min_match, skip, reverse, p, lengths):
    """The reference prefix scan for one window; fills ``lengths``, returns candidacy."""
    k_len = adapter.shape[0]
    max_mm = min_match.shape[0] - 1
    for m in range(max_mm + 1):
        lengths[m] = 0
    mm = 0
    candidate = False
    for k in range(skip, k_len):
        if reverse:
            base = sequence[p + k_len - 1 - k]
        else:
            base = sequence[p + k]
        if base & adapter[k]:
            for m in range(mm, max_mm + 1):
                lengths[m] = k + 1 - skip
            if k + 1 - skip >= min_match[mm]:
                candidate = True
        else:
            mm += 1
            if mm > max_mm:
                break
    return candidate


@njit(parallel=True, cache=True)
def adapter_candidates(sequence, adapter, min_match, skip=0, reverse=False):
    """Candidate windows and their match lengths: a fast ``adapter_match_lengths``.

    Same arguments and rules as :func:`adapter_match_lengths` (which is the
    reference this is tested against), but returns only the candidates, as
    ``(starts, lengths)``: sorted int64 window starts and their int8
    ``(n, len(min_match))`` lengths by mismatch budget.

    With ``reverse``, windows are matched on the reverse complement in place:
    window ``p`` is ``sequence[p:p + len(adapter)]`` read backwards and
    complemented, and ``adapter`` must then hold the *complemented* adapter
    masks. ``p`` is the window's leftmost base either way, so minus-strand
    starts come out sorted without reversing the sequence.

    A vectorized pre-check (``_adapter_maybe``) rejects nearly every
    non-candidate; only the rest get the per-window prefix scan. Two passes
    over chunks (count, then fill at each chunk's offset) keep the output
    compact without whole-sequence scratch arrays.
    """
    n = sequence.shape[0]
    k_len = adapter.shape[0]
    n_budgets = min_match.shape[0]
    n_windows = n - k_len + 1
    if n_windows < 0:
        n_windows = 0
    n_chunks = (n_windows + _ADAPTER_CHUNK - 1) // _ADAPTER_CHUNK
    counts = np.zeros(n_chunks, dtype=np.int64)
    for chunk in prange(n_chunks):
        lo = chunk * _ADAPTER_CHUNK
        width = min(lo + _ADAPTER_CHUNK, n_windows) - lo
        maybe = np.empty(width, dtype=np.uint8)
        mm = np.empty(width, dtype=np.uint8)
        scratch = np.empty(n_budgets, dtype=np.int8)
        _adapter_maybe(sequence, adapter, min_match, skip, reverse, lo, width, maybe, mm)
        found = 0
        for i in range(width):
            if maybe[i] and _adapter_scan(sequence, adapter, min_match, skip, reverse, lo + i, scratch):
                found += 1
        counts[chunk] = found
    offsets = np.zeros(n_chunks + 1, dtype=np.int64)
    for chunk in range(n_chunks):
        offsets[chunk + 1] = offsets[chunk] + counts[chunk]
    starts = np.empty(offsets[n_chunks], dtype=np.int64)
    lengths = np.empty((offsets[n_chunks], n_budgets), dtype=np.int8)
    for chunk in prange(n_chunks):
        lo = chunk * _ADAPTER_CHUNK
        width = min(lo + _ADAPTER_CHUNK, n_windows) - lo
        maybe = np.empty(width, dtype=np.uint8)
        mm = np.empty(width, dtype=np.uint8)
        scratch = np.empty(n_budgets, dtype=np.int8)
        _adapter_maybe(sequence, adapter, min_match, skip, reverse, lo, width, maybe, mm)
        out = offsets[chunk]
        for i in range(width):
            if maybe[i] and _adapter_scan(sequence, adapter, min_match, skip, reverse, lo + i, scratch):
                starts[out] = lo + i
                for b in range(n_budgets):
                    lengths[out, b] = scratch[b]
                out += 1
    return starts, lengths


@njit(cache=True)
def adapter_class_ids(lengths):
    """Map ``(n, budgets)`` adapter match lengths to 10 mutually exclusive calibration classes.

    Exact (0-mismatch) classes: 0=``3/0``, 1=``4/0``, 2=``5/0``, 3=``6/0``,
    4=``7/0``, 5=``8-9/0``, 6=``10+/0``. One-mismatch classes (with shorter
    exact prefix): 7=``5-7/1``, 8=``8-9/1``, 9=``10+/1``.
    """
    n = lengths.shape[0]
    has_mm1 = lengths.shape[1] > 1
    out = np.empty(n, dtype=np.int8)
    for i in range(n):
        l0 = lengths[i, 0]
        l1 = lengths[i, 1] if has_mm1 else l0
        if l0 >= 10:
            out[i] = 6
        elif l1 >= 10:
            out[i] = 9
        elif l0 >= 8:
            out[i] = 5
        elif l1 >= 8:
            out[i] = 8
        elif l0 == 7:
            out[i] = 4
        elif l0 == 6:
            out[i] = 3
        elif l0 == 5:
            out[i] = 2
        elif l0 == 4:
            out[i] = 1
        elif l0 == 3:
            out[i] = 0
        elif l1 >= 5:
            out[i] = 7
        else:
            out[i] = -1
    return out


@njit(cache=True)
def adapter_class_sums(signal, anchors, class_ids, source, offset, cap):
    """Accumulate raw and per-site-capped artifact/flank sums per calibration class.

    ``anchors`` are genomic anchor coordinates (plus: window start; minus:
    window start + adapter length). ``offset`` is 1 for ``"+"`` and 0 for
    ``"-"``, so the artifact base is ``anchor - offset``. Returns
    ``(sum_v, sum_mu, sum_v_cap, sum_mu_cap, counts)`` over the 10 classes.
    """
    sv = np.zeros(10, dtype=np.float64)
    sm = np.zeros(10, dtype=np.float64)
    svc = np.zeros(10, dtype=np.float64)
    smc = np.zeros(10, dtype=np.float64)
    cnt = np.zeros(10, dtype=np.int64)
    length = signal.shape[0]
    denom = float(2 * source - 1)
    for i in range(anchors.shape[0]):
        anchor = anchors[i]
        lo = anchor - source
        hi = anchor + source
        if lo < 0 or hi > length:
            continue
        idx = anchor - offset
        v = float(signal[idx])
        tot = 0.0
        for j in range(lo, hi):
            tot += float(signal[j])
        mu = (tot - v) / denom
        c = class_ids[i]
        if c < 0:
            continue
        cnt[c] += 1
        sv[c] += v
        sm[c] += mu
        svc[c] += v if v < cap else cap
        smc[c] += mu if mu < cap else cap
    return sv, sm, svc, smc, cnt


# ---------------------------------------------------------------------------
# Motif matching
# ---------------------------------------------------------------------------

_MOTIF_CHUNK = 1 << 16
#: Longest motif ``motif_window_mask`` handles: counts live in the low 7 bits
#: of a uint8, with the top bit marking a non-A/C/G/T base.
MAX_MASK_MOTIF_LENGTH = 127


@njit(parallel=True, cache=True)
def sequence_codes(sequence, lut):
    """``lut[sequence]`` (byte -> base code), in parallel."""
    out = np.empty(sequence.shape[0], dtype=np.uint8)
    for i in prange(sequence.shape[0]):
        out[i] = lut[sequence[i]]
    return out


@njit(parallel=True, cache=True)
def motif_window_mask(codes, pattern, max_mismatches):
    """Whether each window of ``codes`` matches ``pattern`` within Hamming distance.

    ``codes`` holds one base code per position (A=0, C=1, G=2, T=3, any case;
    4 for anything else; see ``kackle.motifs._sequence_codes``) and
    ``pattern`` the motif's codes (0-3), at most ``MAX_MASK_MOTIF_LENGTH``
    long. Entry ``p`` is true when ``codes[p:p + k]`` is all A/C/G/T and at
    most ``max_mismatches`` bases differ from the pattern, for ``p`` in
    ``[0, len(codes) - k]``. ``kackle.motifs._python_window_starts`` is the
    independent reference this is tested against, and the fallback when numba
    JIT is disabled.

    Each chunk of windows counts its mismatches one pattern column at a time
    over contiguous slices, so the inner loop is branch-free and vectorizes.
    The count stays in the low 7 bits of a uint8; a non-A/C/G/T base sets the
    top bit, which no later addition can clear, so that window never passes.
    """
    k = pattern.shape[0]
    n_windows = codes.shape[0] - k + 1
    if k == 0 or n_windows <= 0:
        return np.zeros(0, dtype=np.bool_)
    out = np.empty(n_windows, dtype=np.bool_)
    n_chunks = (n_windows + _MOTIF_CHUNK - 1) // _MOTIF_CHUNK
    for chunk in prange(n_chunks):
        lo = chunk * _MOTIF_CHUNK
        width = min(lo + _MOTIF_CHUNK, n_windows) - lo
        counts = np.zeros(width, dtype=np.uint8)
        for j in range(k):
            column = codes[lo + j : lo + j + width]
            pj = pattern[j]
            for i in range(width):
                c = column[i]
                counts[i] = (counts[i] + (c != pj)) | ((c >> 2) << 7)
        window = out[lo : lo + width]
        for i in range(width):
            window[i] = counts[i] <= max_mismatches
    return out


@njit(parallel=True, cache=True)
def track_window_sums(signal, site_count, flank, absolute):
    """Metaplot sums ``sum_i signal[c_i + k]`` for ``k`` in ``[-flank, flank]``.

    ``site_count[q + flank]`` is the number of sites starting at ``q`` (see
    ``kackle.plotting._site_count_vector``). One pass over ``signal`` adds
    each nonzero, finite base ``p`` (its absolute value with ``absolute``)
    times ``site_count[p - k + flank]`` to offset ``k``, so only covered
    bases cost anything and no position arrays are built. Blocks of bases
    are summed in parallel into their own rows, then added up.
    """
    n = signal.shape[0]
    w = 2 * flank + 1
    # A fixed block count (enough for any thread count) keeps the kernel cacheable.
    blocks = min(256, n // 4096 + 1)
    size = (n + blocks - 1) // blocks
    partial = np.zeros((blocks, w), dtype=np.float64)
    for b in prange(blocks):
        for p in range(b * size, min(n, (b + 1) * size)):
            v = np.float64(signal[p])
            if v == 0.0 or not np.isfinite(v):
                continue
            if absolute and v < 0.0:
                v = -v
            # Offset index j = k + flank reads site_count[p - k + flank].
            top = p + 2 * flank
            for j in range(w):
                partial[b, j] += v * site_count[top - j]
    return partial.sum(axis=0)


@njit(parallel=True, cache=True)
def float_to_counts(values, counts, absolute):
    """``counts[i] = int32(values[i])`` (of ``abs(values[i])`` with ``absolute``).

    ``counts`` may be ``values.view(np.int32)``: each base is read before it
    is overwritten, so a float32 read buffer becomes int32 counts without a
    second array. Truncates toward zero, as ``astype(np.int32)`` does.
    """
    for i in prange(values.shape[0]):
        x = values[i]
        if absolute and x < 0:
            x = -x
        counts[i] = np.int32(x)


# --- kackle-scan: adapter look-alike enrichment (see kackle.scan) --------------------


@njit(parallel=True, nogil=True, cache=True)
def pack_codes(codes):
    """Base codes (0..3, 4 = not A/C/G/T) -> 2-bit packed bytes, 4 bases a byte (4 -> 0).

    The non-A/C/G/T bases are kept separately, as :func:`n_runs`.
    """
    n = codes.shape[0]
    packed = np.zeros((n + 3) // 4, np.uint8)
    for j in prange(packed.shape[0]):
        byte = 0
        for r in range(4):
            i = 4 * j + r
            if i < n and codes[i] < 4:
                byte |= codes[i] << (2 * r)
        packed[j] = byte
    return packed


@njit(parallel=True, nogil=True, cache=True)
def unpack_codes(packed, runs, out):
    """Inverse of :func:`pack_codes`: fill ``out`` (its length is the base count).

    ``runs`` is an ``(m, 2)`` array of ``[start, end)`` runs of non-A/C/G/T
    bases, which come back as 4.
    """
    n = out.shape[0]
    for j in prange(packed.shape[0]):
        byte = packed[j]
        for r in range(4):
            i = 4 * j + r
            if i < n:
                out[i] = (byte >> (2 * r)) & 3
    for t in prange(runs.shape[0]):
        for i in range(runs[t, 0], runs[t, 1]):
            out[i] = 4


@njit(nogil=True, cache=True)
def n_runs(codes):
    """``[start, end)`` runs of non-A/C/G/T bases (code 4), as an ``(m, 2)`` int64 array."""
    n = codes.shape[0]
    m = 0
    for i in range(n):
        if codes[i] == 4 and (i == 0 or codes[i - 1] != 4):
            m += 1
    runs = np.empty((m, 2), np.int64)
    t = -1
    for i in range(n):
        if codes[i] == 4:
            if i == 0 or codes[i - 1] != 4:
                t += 1
                runs[t, 0] = i
            runs[t, 1] = i + 1
    return runs


@njit(parallel=True, nogil=True, cache=True)
def revcomp_codes(codes, out):
    """Reverse complement of base codes into ``out`` (4 stays 4)."""
    n = codes.shape[0]
    for i in prange(n):
        c = codes[n - 1 - i]
        out[i] = 3 - c if c < 4 else 4


@njit(parallel=True, nogil=True, cache=True)
def scan_site_codes(codes, child, start3, max_len, out, none):
    """Site detection for ``kackle-scan``: ``out[p]`` = deepest tree node matched at p.

    The tree (``kackle.scan.site_tree``) holds every string of length 3..k and
    every candidate prefix. The walk starts at the node of the 3-mer at p and
    follows the sequence while the tree has a child for the next base, for at
    most ``max_len`` bases; ``out[p]`` is ``none`` if the 3-mer isn't all
    A/C/G/T. The node's depth-k ancestor is the k-mer at p and its candidate
    prefix ancestors are the candidates matching there, so a scan needs only
    this array.
    """
    n = codes.shape[0]
    for p in prange(n):
        out[p] = none
        if p + 2 >= n:
            continue
        c0, c1, c2 = codes[p], codes[p + 1], codes[p + 2]
        if c0 >= 4 or c1 >= 4 or c2 >= 4:
            continue
        node = start3[c0 * 16 + c1 * 4 + c2]
        depth = 3
        while depth < max_len and p + depth < n:
            c = codes[p + depth]
            if c >= 4 or child[node, c] < 0:
                break
            node = child[node, c]
            depth += 1
        out[p] = node


@njit(parallel=True, nogil=True, cache=True)
def scan_site_counts(site, lo, hi, n_nodes, none, n_blocks):
    """Sites in ``[lo, hi)`` by deepest node, as per-block counts ``(n_blocks, n_nodes)``."""
    counts = np.zeros((n_blocks, n_nodes), np.int64)
    step = (hi - lo + n_blocks - 1) // n_blocks
    for b in prange(n_blocks):
        for p in range(lo + b * step, min(hi, lo + (b + 1) * step)):
            node = site[p]
            if node != none:
                counts[b, node] += 1
    return counts


@njit(parallel=True, nogil=True, cache=True)
def scan_nonzero(
    nz, vals, n, reverse, site, node_kmer, lo, hi, offsets, skips, bg_offsets,
    n_kmer, n_nodes, none, n_blocks, do_kmers,
):
    """Scatter each nonzero signal base into the sums of every site that reads it.

    ``nz`` holds the genome (forward) positions of a strand's nonzero bases
    and ``vals`` their absolute values. With ``reverse`` the sequence is the
    reverse complement, so a base's oriented position is ``n - 1 - g``. Only
    sites ``p`` in ``[lo, hi)`` count. A site's artifact base is ``p - 1``
    (``p - 1 - skip`` for a candidate with ``skip`` leading Ns), and its
    background is the mean over ``artifact base + bg_offsets``.

    Base ``q`` is therefore

    - the signal at offset ``d`` of the k-mer site ``q - d``, for each of ``offsets``;
    - the artifact base of candidate site ``q + 1 + skip``;
    - part of the background of sites ``q + 1 + skip - e``, for each ``e`` in
      ``bg_offsets`` (symmetric, so the sign doesn't matter).

    ``site`` holds :func:`scan_site_codes` nodes and ``node_kmer`` maps a node
    to its k-mer (-1 above depth k). Candidate sums go to each site's deepest
    node, per skip; the caller adds them up the tree. ``do_kmers`` False skips
    the k-mer table. Returns per-block sums: k-mer x offset signal, k-mer
    background, and node x skip signal and background.
    """
    n_off = offsets.shape[0]
    n_skip = skips.shape[0]
    n_bg = bg_offsets.shape[0]
    width = float(n_bg)
    kart = np.zeros((n_blocks, n_kmer, n_off))
    kbg = np.zeros((n_blocks, n_kmer))
    dart = np.zeros((n_blocks, n_skip, n_nodes))
    dbg = np.zeros((n_blocks, n_skip, n_nodes))
    m = nz.shape[0]
    step = (m + n_blocks - 1) // n_blocks
    for b in prange(n_blocks):
        for i in range(b * step, min(m, (b + 1) * step)):
            g = nz[i]
            v = vals[i]
            q = n - 1 - g if reverse else g
            w = v / width
            if do_kmers:
                for j in range(n_off):
                    p = q - offsets[j]
                    if lo <= p < hi and site[p] != none:
                        c = node_kmer[site[p]]
                        if c >= 0:
                            kart[b, c, j] += v
                for e in range(n_bg):
                    p = q + 1 + bg_offsets[e]
                    if lo <= p < hi and site[p] != none:
                        c = node_kmer[site[p]]
                        if c >= 0:
                            kbg[b, c] += w
            for s in range(n_skip):
                p = q + 1 + skips[s]
                if lo <= p < hi and site[p] != none:
                    dart[b, s, site[p]] += v
                for e in range(n_bg):
                    p = q + 1 + skips[s] + bg_offsets[e]
                    if lo <= p < hi and site[p] != none:
                        dbg[b, s, site[p]] += w
    return kart, kbg, dart, dbg


@njit(parallel=True, cache=True, nogil=True)
def scan_profile(nz, vals, n, reverse, site, lo, hi, skips, prof_offsets, n_nodes, none, n_blocks):
    """Signal around candidate sites, by each site's deepest node (``kackle-scan`` metaplots).

    Same conventions as :func:`scan_nonzero`. Base ``q`` is at offset ``e``
    from the artifact base of site ``q + 1 + skip - e``, for each ``e`` in
    ``prof_offsets``. Returns per-block sums ``(n_blocks, n_skip, n_offsets,
    n_nodes)``; the caller adds them up the tree.
    """
    n_off = prof_offsets.shape[0]
    n_skip = skips.shape[0]
    prof = np.zeros((n_blocks, n_skip, n_off, n_nodes))
    m = nz.shape[0]
    step = (m + n_blocks - 1) // n_blocks
    for b in prange(n_blocks):
        for i in range(b * step, min(m, (b + 1) * step)):
            v = vals[i]
            q = n - 1 - nz[i] if reverse else nz[i]
            for s in range(n_skip):
                for j in range(n_off):
                    p = q + 1 + skips[s] - prof_offsets[j]
                    if lo <= p < hi and site[p] != none:
                        prof[b, s, j, site[p]] += v
    return prof


@njit(cache=True, nogil=True, inline="always")
def _lower_bound(a, x):
    """Number of entries of sorted ``a`` below ``x`` (``np.searchsorted(a, x, 'left')``)."""
    lo, hi = 0, a.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(parallel=True, nogil=True, cache=True)
def scan_window_sweep(nz, csum, glo, ghi, flank_in, flank_out, cap, hist, bin_lo, bins_per_octave,
                      n_blocks, hot_pos, hot_excess):
    """Background-window sums of a sparse track at every position, by constant segments.

    ``nz`` are a track's sorted nonzero positions and ``csum`` the cumulative sum
    of their values (``csum[i]`` = sum of the first i). The window of position
    g is ``[g - flank_out, g - flank_in] U [g + flank_in, g + flank_out]``
    (``kackle-scan``'s background), and its mean the sum over ``2 * (flank_out -
    flank_in + 1)`` bases. The sum only changes at ``nz -/+ flank_out`` and
    ``nz -/+ (flank_in - 1)``-type breakpoints, so the sweep visits segments of
    equal sum, not bases, in ``n_blocks`` parallel position blocks of ``[glo, ghi)``.

    - ``hist`` (length > 0): adds each segment's length to the log2 bin of
      its nonzero mean (``floor(log2(mean) * bins_per_octave) - bin_lo``, clamped).
    - ``cap`` > 0: counts positions whose mean exceeds ``cap``; with
      ``hot_pos`` sized to that count, a second sweep also fills ``hot_pos`` /
      ``hot_excess`` (position, mean - cap) in position order.

    Returns the count of positions with mean > ``cap`` (0 without a cap).
    """
    width = 2.0 * (flank_out - flank_in + 1)
    n_bins = hist.shape[0]
    fill = hot_pos.shape[0] > 0
    span = max(ghi - glo, 0)
    step = (span + n_blocks - 1) // n_blocks if span > 0 else 1
    block_hist = np.zeros((n_blocks, n_bins), np.int64)
    counts = np.zeros(n_blocks, np.int64)
    offs = np.zeros(n_blocks, np.int64)
    m = nz.shape[0]
    for phase in range(2 if fill else 1):
        if phase == 1:
            total = 0
            for b in range(n_blocks):
                offs[b] = total
                total += counts[b]
        for b in prange(n_blocks):
            g0 = glo + b * step
            g1 = min(ghi, g0 + step)
            if g0 >= g1:
                continue
            # Pointers: i1 = #nz < g - flank_out, i2 = #nz < g - flank_in + 1,
            # i3 = #nz < g + flank_in, i4 = #nz < g + flank_out + 1.
            i1 = _lower_bound(nz, g0 - flank_out)
            i2 = _lower_bound(nz, g0 - flank_in + 1)
            i3 = _lower_bound(nz, g0 + flank_in)
            i4 = _lower_bound(nz, g0 + flank_out + 1)
            g = g0
            c = 0
            k = offs[b]
            while g < g1:
                # Next position where a pointer moves (nz[i] reaches the window edge).
                nxt = g1
                if i1 < m:
                    nxt = min(nxt, nz[i1] + flank_out + 1)
                if i2 < m:
                    nxt = min(nxt, nz[i2] + flank_in)
                if i3 < m:
                    nxt = min(nxt, nz[i3] - flank_in + 1)
                if i4 < m:
                    nxt = min(nxt, nz[i4] - flank_out)
                nxt = max(nxt, g + 1)
                mean = (csum[i2] - csum[i1] + csum[i4] - csum[i3]) / width
                if mean > 0.0:
                    seg = min(nxt, g1) - g
                    if n_bins > 0 and phase == 0:
                        j = int(math.floor(math.log2(mean) * bins_per_octave)) - bin_lo
                        j = min(max(j, 0), n_bins - 1)
                        block_hist[b, j] += seg
                    if cap > 0.0 and mean > cap:
                        if phase == 0:
                            c += seg
                        else:
                            for x in range(g, g + seg):
                                hot_pos[k] = x
                                hot_excess[k] = mean - cap
                                k += 1
                g = nxt
                while i1 < m and nz[i1] < g - flank_out:
                    i1 += 1
                while i2 < m and nz[i2] < g - flank_in + 1:
                    i2 += 1
                while i3 < m and nz[i3] < g + flank_in:
                    i3 += 1
                while i4 < m and nz[i4] < g + flank_out + 1:
                    i4 += 1
            if phase == 0:
                counts[b] = c
    for b in range(n_blocks):
        for j in range(n_bins):
            hist[j] += block_hist[b, j]
    total = 0
    for b in range(n_blocks):
        total += counts[b]
    return total


@njit(nogil=True, cache=True)
def scan_hot_excess(
    nz, vals, n, reverse, site, node_kmer, lo, hi, offsets, skips, cap, hot_pos, hot_excess,
    n_kmer, n_nodes, none, do_kmers,
):
    """What capping takes off :func:`scan_nonzero`'s sums, for capped sums by subtraction.

    Capping a site's artifact-base value (or background mean) at ``cap`` takes
    ``value - cap`` off its sums when the value is above ``cap``, and nothing
    otherwise, so capped sums are the raw sums minus these excesses, which come
    only from the few bases above the cap. Signal: each nonzero base above
    ``cap`` (``nz``, ``vals``), at every k-mer offset and candidate artifact
    base it is. Background: ``hot_pos`` (genome positions whose background
    mean is above ``cap``, from :func:`scan_window_sweep`) and ``hot_excess``
    (mean - cap), at the artifact base of each site. Same conventions and
    return layout as :func:`scan_nonzero`, without the block axis.
    """
    n_off = offsets.shape[0]
    n_skip = skips.shape[0]
    kart = np.zeros((n_kmer, n_off))
    kbg = np.zeros(n_kmer)
    dart = np.zeros((n_skip, n_nodes))
    dbg = np.zeros((n_skip, n_nodes))
    for i in range(nz.shape[0]):
        v = vals[i]
        if not v > cap:
            continue
        e = v - cap
        q = n - 1 - nz[i] if reverse else nz[i]
        if do_kmers:
            for j in range(n_off):
                p = q - offsets[j]
                if lo <= p < hi and site[p] != none:
                    c = node_kmer[site[p]]
                    if c >= 0:
                        kart[c, j] += e
        for s in range(n_skip):
            p = q + 1 + skips[s]
            if lo <= p < hi and site[p] != none:
                dart[s, site[p]] += e
    for i in range(hot_pos.shape[0]):
        t = n - 1 - hot_pos[i] if reverse else hot_pos[i]
        e = hot_excess[i]
        if do_kmers:
            p = t + 1
            if lo <= p < hi and site[p] != none:
                c = node_kmer[site[p]]
                if c >= 0:
                    kbg[c] += e
        for s in range(n_skip):
            p = t + 1 + skips[s]
            if lo <= p < hi and site[p] != none:
                dbg[s, site[p]] += e
    return kart, kbg, dart, dbg


@njit(parallel=True, nogil=True, cache=True)
def scan_select_sites(site, keep, lo, hi, none, n_blocks):
    """Positions p in ``[lo, hi)`` whose deepest node has ``keep[node] >= 0``, in order."""
    span = max(hi - lo, 0)
    step = (span + n_blocks - 1) // n_blocks if span > 0 else 1
    counts = np.zeros(n_blocks, np.int64)
    for b in prange(n_blocks):
        c = 0
        for p in range(lo + b * step, min(hi, lo + (b + 1) * step)):
            node = site[p]
            if node != none and keep[node] >= 0:
                c += 1
        counts[b] = c
    offs = np.zeros(n_blocks + 1, np.int64)
    for b in range(n_blocks):
        offs[b + 1] = offs[b] + counts[b]
    out = np.empty(offs[n_blocks], np.int64)
    for b in prange(n_blocks):
        k = offs[b]
        for p in range(lo + b * step, min(hi, lo + (b + 1) * step)):
            node = site[p]
            if node != none and keep[node] >= 0:
                out[k] = p
                k += 1
    return out


#: Poisson(1) CDF, for bootstrap weights (P(K > 12) < 1e-10).
_POISSON1_CDF = np.cumsum(np.array([math.exp(-1.0) / math.factorial(i) for i in range(13)]))


@njit(nogil=True, cache=True, inline="always")
def _site_values(nz, vals, csum, g, flank_in, flank_out, width, cap):
    """Artifact-base value at genome position g and its background mean, each capped (cap <= 0: none)."""
    m = nz.shape[0]
    j = _lower_bound(nz, g)
    a = vals[j] if j < m and nz[j] == g else 0.0
    b = (csum[_lower_bound(nz, g - flank_in + 1)] - csum[_lower_bound(nz, g - flank_out)]
         + csum[_lower_bound(nz, g + flank_out + 1)] - csum[_lower_bound(nz, g + flank_in)]) / width
    if cap > 0.0:
        a = min(a, cap)
        b = min(b, cap)
    return a, b


@njit(parallel=True, nogil=True, cache=True)
def scan_bootstrap(
    nz0, vals0, csum0, nz1, vals1, csum1, n, reverse, pos, site, keep, skips, flank_in, flank_out, cap, key,
    boot_art, boot_bg,
):
    """Poisson-bootstrap sums of capped values over the sites at ``pos``.

    Each site (position p on one sequence strand) gets weight ``w_r`` ~
    Poisson(1) in replicate r, a function of ``(key, p, r)`` only, so the
    weights don't depend on threads or chromosome order. Its artifact-base
    value (base ``p - 1 - skip``) and background mean (as in
    :func:`scan_nonzero`), each capped at ``cap`` (``cap <= 0`` = no cap), are
    read from both sparse tracks: track 0 (``nz0``, ``vals0``, ``csum0`` =
    cumulative sum, length m + 1) is the sequence strand's own (orientation
    0, same), track 1 the other (orientation 1). ``w_r`` times them is added
    to ``boot_art[r, o, s, keep[site[p]]]`` and ``boot_bg`` for every skip s.
    """
    n_sites = pos.shape[0]
    n_skip = skips.shape[0]
    n_rep = boot_art.shape[0]
    width = 2.0 * (flank_out - flank_in + 1)
    art = np.zeros((n_sites, 2, n_skip))
    bg = np.zeros((n_sites, 2, n_skip))
    live = np.zeros(n_sites, np.bool_)
    for i in prange(n_sites):
        for s in range(n_skip):
            t = pos[i] - 1 - skips[s]
            g = n - 1 - t if reverse else t
            a0, b0 = _site_values(nz0, vals0, csum0, g, flank_in, flank_out, width, cap)
            a1, b1 = _site_values(nz1, vals1, csum1, g, flank_in, flank_out, width, cap)
            art[i, 0, s] = a0
            bg[i, 0, s] = b0
            art[i, 1, s] = a1
            bg[i, 1, s] = b1
            if a0 > 0.0 or b0 > 0.0 or a1 > 0.0 or b1 > 0.0:
                live[i] = True
    cdf = _POISSON1_CDF
    for r in prange(n_rep):
        for i in range(n_sites):
            if not live[i]:
                continue
            u = keyed_uniform(key, pos[i], r)
            w = 0
            while w < cdf.shape[0] - 1 and u > cdf[w]:
                w += 1
            if w == 0:
                continue
            d = keep[site[pos[i]]]
            for o in range(2):
                for s in range(n_skip):
                    boot_art[r, o, s, d] += w * art[i, o, s]
                    boot_bg[r, o, s, d] += w * bg[i, o, s]
