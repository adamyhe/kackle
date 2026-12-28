"""Adapter look-alike sites: candidate artifact sites derived from an adapter sequence.

The artifact kackle corrects comes from primer mispriming on stretches of a
real fragment that resemble the 3' adapter. The read then ends on the base
just before the look-alike (the artifact base). A position is a candidate
when the RNA-sense sequence starting there matches the adapter's 5' end for
long enough (see :func:`kackle.computation.adapter_match_lengths`; the
pipeline runs the faster :func:`kackle.computation.adapter_candidates`). Leading
``N``s (a UMI at the adapter's 5' end) are skipped: they stay part of the
look-alike window, so the artifact base is still the base before it, but
they are not compared and don't count toward match length. The match
length, and optionally its number of mismatches, set the site's screening
threshold, since a longer or cleaner match is a stronger artifact.

:class:`AdapterSiteProvider` exposes the same ``starts_for_chrom`` /
``starts_for_region`` interface as :class:`kackle.motifs.FastaMotifSiteProvider`,
with one pseudo-spec per threshold tier, so chunk planning and region reads
work unchanged. ``pass_thresholds`` tells the correction pipeline to screen
all tiers together in one pass (:func:`kackle.computation.correct_adapter_sites`).
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from kackle.bigwig import read_chrom_values
from kackle.computation import (
    adapter_candidates,
    adapter_class_ids,
    adapter_class_sums,
    sequence_codes,
)
from kackle.motifs import MotifSpec, thread_fasta
from kackle.site_cache import CachedSitesMixin

STRANDS = ("+", "-")

#: TruSeq small-RNA 3' adapter (5' end), the usual PRO-seq 3' adapter.
DEFAULT_ADAPTER = "TGGAATTCTCGG"
#: Shortest adapter prefix that makes a candidate, by number of mismatches in it.
DEFAULT_MIN_MATCH = (3, 5)
#: ``(min match length, max mismatches or None for any, fold threshold or
#: None for the provider's ``threshold``, min reads or None for the run's
#: ``min_reads``)`` tiers. Exact matches of 3 bases (bare TGG) at
#: ``threshold``; exact 4+ (TGGA...) at 7x; any match of 8+ at 5x, 10+ at 3x.
#: The exact-3 tier keeps bare TGG out of the base tier, whose sites (short
#: matches with a mismatch) need ``DEFAULT_BASE_MIN_READS`` reads.
DEFAULT_TIERS = ((3, 0, None, None), (4, 0, 7.0, None), (8, None, 5.0, None), (10, None, 3.0, None))
#: Minimum artifact-base count for sites that qualify for no tier.
DEFAULT_BASE_MIN_READS = 2

IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T", "U": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
_BIT = {"A": 1, "C": 2, "G": 4, "T": 8}

_SEQ_MASK = np.zeros(256, dtype=np.uint8)
for _base, _bit in _BIT.items():
    _SEQ_MASK[ord(_base)] = _SEQ_MASK[ord(_base.lower())] = _bit
# Complement of a 4-bit mask: A<->T (1<->8), C<->G (2<->4).
_COMPLEMENT = np.array(
    [sum(1 << (3 - b) for b in range(4) if m >> b & 1) for m in range(16)], dtype=np.uint8
)


def adapter_masks(adapter):
    """IUPAC adapter string -> uint8 bitmask array."""
    adapter = adapter.upper()
    bad = sorted(set(adapter) - set(IUPAC))
    if not adapter or bad:
        raise ValueError(f"Adapter must be non-empty IUPAC nucleotides; got {bad or 'empty'}")
    return np.array([sum(_BIT[b] for b in IUPAC[c]) for c in adapter], dtype=np.uint8)


def sequence_masks(sequence):
    """Sequence string -> uint8 bitmasks (0 for anything but A/C/G/T, any case)."""
    raw = np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)
    return sequence_codes(raw, _SEQ_MASK)


def parse_min_match(text):
    """``"3,5"`` -> ``(3, 5)``: shortest candidate prefix with 0, 1, ... mismatches."""
    values = tuple(int(v) for v in str(text).split(",") if v.strip())
    if not values or values[0] < 1 or any(b < a for a, b in zip(values, values[1:])):
        raise ValueError("min match lengths must be positive and non-decreasing")
    return values


def _tier_key(tier):
    return (tier[0], float("inf") if tier[1] is None else tier[1])


def normalize_tiers(tiers):
    """Sorted ``(length, max_mm or None, fold, min_reads or None)`` tiers.

    ``(length, fold)`` means any mismatches; a 3-tuple leaves ``min_reads``
    to the run's ``min_reads``. A ``fold`` of ``None`` means the provider's
    ``threshold``.
    """
    out = []
    for tier in tiers:
        if len(tier) == 2:
            tier = (tier[0], None, tier[1])
        if len(tier) == 3:
            tier = (*tier, None)
        length, max_mm, fold, min_reads = tier
        if (
            int(length) < 1
            or (max_mm is not None and int(max_mm) < 0)
            or (fold is not None and float(fold) <= 0)
            or (min_reads is not None and int(min_reads) < 1)
        ):
            raise ValueError(f"bad tier {tier!r}")
        out.append((
            int(length),
            None if max_mm is None else int(max_mm),
            None if fold is None else float(fold),
            None if min_reads is None else int(min_reads),
        ))
    out.sort(key=_tier_key)
    if any(_tier_key(a) == _tier_key(b) for a, b in zip(out, out[1:])):
        raise ValueError("tiers must differ in match length or mismatch limit")
    return tuple(out)


def parse_tiers(text):
    """``"3/0,4/0:7,8:5:2"`` -> ``((3, 0, None, None), (4, 0, 7.0, None), (8, None, 5.0, 2))``.

    ``LEN:FOLD`` applies to matches of at least LEN bases with any number of
    mismatches; ``LEN/MAXMM:FOLD`` only to those with at most MAXMM. A
    missing or empty FOLD (``3/0``, ``3/0::1``) means the threshold
    (``-r``). An optional ``:MINREADS`` sets the tier's minimum
    artifact-base count (otherwise the run's ``min_reads``). An empty string
    gives no tiers.
    """
    tiers = []
    for item in str(text).split(","):
        if not item.strip():
            continue
        try:
            cond, *rest = item.split(":")
            if len(rest) > 2:
                raise ValueError
            fold, min_reads = (rest + ["", ""])[:2]
            length, _, max_mm = cond.partition("/")
            tiers.append((
                int(length),
                int(max_mm) if max_mm.strip() else None,
                float(fold) if fold.strip() else None,
                int(min_reads) if min_reads.strip() else None,
            ))
        except ValueError:
            raise ValueError(f"tier {item!r} is not LEN[/MAXMM][:FOLD[:MINREADS]]") from None
    return normalize_tiers(tiers)


@dataclass
class AdapterSiteProvider(CachedSitesMixin):
    """Locate adapter look-alike sites one chromosome (or region) at a time.

    Sites come back as one ``{strand: starts}`` dict per threshold tier
    (``motif_specs`` holds one pseudo-spec per tier, each with the full
    adapter as its motif). A site's window is the ``len(adapter)`` bases of
    the look-alike, so a minus anchor is ``start + len(adapter)``, as for
    motif specs. Leading ``N``s in the adapter are in the window but are
    skipped by the matcher, so lengths (``min_match``, tier lengths) count
    from the first fixed base. A site qualifies for a tier when some adapter prefix of at
    least the tier's length matches with at most its mismatches (so an exact
    TGGA followed by a mismatch still qualifies for ``4/0``), and goes to the qualifying
    tier with the lowest fold (the first one on a tie). Tier 0 holds sites
    that qualify for none and uses ``threshold`` (as does a tier whose fold
    is ``None``) and ``base_min_reads``. A tier's minimum read count
    (``pass_min_reads``; ``None`` means the run's ``min_reads``) does not
    affect which tier a site goes to. Only windows that fit
    entirely inside the chromosome are reported.

    With ``site_cache_dir``, each site's match lengths are cached (see
    :mod:`kackle.site_cache`), not its tier, so one cache serves any
    ``tiers`` and ``threshold``.
    """

    fasta_fname: str
    adapter: str = DEFAULT_ADAPTER
    min_match: tuple = DEFAULT_MIN_MATCH
    tiers: tuple = DEFAULT_TIERS
    threshold: float = 10.0
    base_min_reads: object = DEFAULT_BASE_MIN_READS
    both_strands: bool = True
    site_cache_dir: str | None = None
    bed6_fnames: None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.adapter = self.adapter.upper()
        self._masks = adapter_masks(self.adapter)
        self._rc_masks = _COMPLEMENT[self._masks]
        #: Leading ``N``s (a UMI): in the window, but not compared or counted.
        self.skip = len(self.adapter) - len(self.adapter.lstrip("N"))
        if self.skip == len(self.adapter):
            raise ValueError("adapter is all N; it needs fixed bases to match")
        self.min_match = tuple(int(v) for v in self.min_match)
        if self.min_match[0] > len(self.adapter) - self.skip:
            raise ValueError("min match length is longer than the adapter (after leading Ns)")
        self.tiers = normalize_tiers(self.tiers)
        if self.base_min_reads is not None:
            if isinstance(self.base_min_reads, bool) or int(self.base_min_reads) != self.base_min_reads \
                    or self.base_min_reads < 1:
                raise ValueError("base_min_reads must be an integer >= 1 or None")
            self.base_min_reads = int(self.base_min_reads)
        thread_fasta(self.fasta_fname)  # build the .fai in the parent
        spec = MotifSpec(self.adapter, len(self.min_match) - 1)
        self.motif_specs = [spec] * (1 + len(self.tiers))
        self._init_site_cache()

    def _site_identity(self):
        return {
            "kind": "adapter",
            "adapter": self.adapter,
            "min_match": list(self.min_match),
            "both_strands": self.both_strands,
        }

    def _live_tables(self, chrom):
        found = self._candidates(chrom, 0, 1 << 62, STRANDS)
        return [(s, {"starts": found[s][0], "lengths": found[s][1]}) for s in STRANDS]

    def _from_tables(self, tables):
        out = [{} for _ in self.motif_specs]
        for strand, columns in tables:
            for tier, arr in enumerate(self._split(columns["starts"], columns["lengths"])):
                out[tier][strand] = arr
        return out

    @property
    def pass_thresholds(self):
        """Fold threshold per tier, in ``motif_specs`` order; one combined pass."""
        return (float(self.threshold),) + tuple(self._fold(t) for t in self.tiers)

    def _fold(self, tier):
        return float(self.threshold) if tier[2] is None else tier[2]

    @property
    def pass_min_reads(self):
        """Minimum artifact-base count per tier (``None``: the run's ``min_reads``)."""
        return (self.base_min_reads,) + tuple(t[3] for t in self.tiers)

    @property
    def max_motif_length(self):
        return len(self.adapter)

    def _tier_of(self, lengths):
        """Tier per site from its ``(n, budgets)`` match lengths by mismatch budget."""
        tier = np.zeros(lengths.shape[0], dtype=np.int64)
        best = np.full(lengths.shape[0], np.inf)
        top = lengths.shape[1] - 1
        for i, spec in enumerate(self.tiers, start=1):
            min_len, max_mm = spec[0], spec[1]
            fold = self._fold(spec)
            budget = top if max_mm is None else min(max_mm, top)
            ok = lengths[:, budget] >= min_len
            ok &= fold < best
            tier[ok] = i
            best[ok] = fold
        return tier

    def _split(self, starts, lengths):
        tier = self._tier_of(lengths)
        out = [starts[tier == i] for i in range(len(self.motif_specs))]
        if not np.isfinite(self.threshold):
            out[0] = np.empty(0, dtype=np.int64)
        return out

    def starts_for_region(self, chrom, start, end, strands=None):
        """Sites whose window starts in ``[start, end)``, one dict per tier."""
        wanted = STRANDS if strands is None else tuple(strands)
        cached = self._cached(chrom, int(start), int(end), wanted)
        if cached is not None:
            return cached
        return self._from_tables(
            [(s, {"starts": p, "lengths": n}) for s, (p, n) in
             self._candidates(chrom, start, end, wanted).items()]
        )

    def _candidates(self, chrom, start, end, wanted):
        """``{strand: (starts, match lengths)}`` for windows starting in ``[start, end)``.

        Strands not in ``wanted`` (and minus without ``both_strands``) are empty.
        """
        k = len(self.adapter)
        budgets = len(self.min_match)
        fasta = thread_fasta(self.fasta_fname)  # per-thread handle: safe across threads
        if chrom not in fasta:
            raise KeyError(f"Chromosome {chrom!r} not found in {self.fasta_fname}")
        length = len(fasta[chrom])
        start = max(0, int(start))
        end = min(int(end), length - k + 1)
        empty = (np.empty(0, dtype=np.int64), np.empty((0, budgets), dtype=np.int8))
        out = dict.fromkeys(STRANDS, empty)
        if end <= start:
            return out
        seq = sequence_masks(str(fasta[chrom][start : end + k - 1]))
        min_match = np.array(self.min_match, dtype=np.int64)
        if "+" in wanted:
            pos, lengths = adapter_candidates(seq, self._masks, min_match, self.skip, False)
            out["+"] = (pos + start, lengths)
        if "-" in wanted and self.both_strands:
            # Matched on the reverse complement in place, with complemented
            # adapter masks; starts are genomic window starts, already sorted.
            pos, lengths = adapter_candidates(seq, self._rc_masks, min_match, self.skip, True)
            out["-"] = (pos + start, lengths)
        return out

    def starts_for_chrom(self, chrom, strands=None):
        """Sites of the whole chromosome, one ``{strand: starts}`` dict per tier."""
        return self.starts_for_region(chrom, 0, 1 << 62, strands)


# ---------------------------------------------------------------------------
# Per-library empirical tier calibration
# ---------------------------------------------------------------------------

#: Mutually exclusive match classes measured by :func:`calibrate_adapter`.
CALIBRATION_CLASSES = (
    "3/0", "4/0", "5/0", "6/0", "7/0", "8-9/0", "10+/0",
    "5-7/1", "8-9/1", "10+/1",
)
#: Minimum capped class enrichment before a match class is screened at all.
CALIBRATION_MIN_ENRICHMENT = 1.5
#: Minimum summed capped flank background for a rare long class to stand on its
#: own; below this, long classes (>= 8 bp) inherit the pooled >= 8 capped ratio.
CALIBRATION_MIN_BG = 10.0
#: Quantile of nonzero values used as the per-site cap during calibration.
CALIBRATION_CAP_QUANTILE = 0.999
#: Floor on the calibration per-site cap so sparse tracks still separate spikes.
CALIBRATION_CAP_MIN = 5.0
#: Chunk size (bp) for streaming bigWig reads during calibration (keeps peak RAM ~1-2 GB).
CALIBRATION_CHUNK_SIZE = 1 << 24

_EXACT_CLASS_SPEC = ((0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 10))
_MM1_CLASS_SPEC = ((7, 5), (8, 8), (9, 10))
_LONG_CLASSES = frozenset((5, 6, 8, 9))


def format_tiers(tiers):
    """Format normalized tiers as a ``--adapter-tiers`` string."""
    parts = []
    for length, max_mm, fold, min_reads in normalize_tiers(tiers):
        head = str(length) if max_mm is None else f"{length}/{max_mm}"
        f_str = "" if fold is None else f"{fold:g}"
        if min_reads is not None:
            parts.append(f"{head}:{f_str}:{min_reads}")
        elif fold is not None:
            parts.append(f"{head}:{f_str}")
        else:
            parts.append(head)
    return ",".join(parts)


def _enrichment_to_rule(enrichment, is_long, min_enrichment, default_min_reads):
    """Map one class's capped enrichment to ``(fold, min_reads)`` or ``None`` (skip)."""
    if not np.isfinite(enrichment) or enrichment < min_enrichment:
        return None
    if enrichment < 3.0:
        return 15.0, max(3, default_min_reads)
    if enrichment < 10.0:
        return 10.0, max(2, default_min_reads)
    if is_long:
        if enrichment >= 100.0:
            return 3.0, max(1, default_min_reads)
        if enrichment >= 30.0:
            return 4.0, max(1, default_min_reads)
        return 6.0, max(1, default_min_reads)
    # Short/medium classes (L <= 7, 5-7/1) keep min_reads >= 2 so sparse
    # gene-body single reads are never wiped out, and stay strictly above
    # the corresponding long-class fold thresholds (7.0 vs 6.0, 5.0 vs 4.0,
    # 4.5 vs 3.0) so long >= 8 tiers always win without fold ties.
    if enrichment < 30.0:
        return 7.0, max(2, default_min_reads)
    if enrichment >= 100.0:
        return 4.5, max(2, default_min_reads)
    return 5.0, max(2, default_min_reads)


def calibrate_tiers_from_enrichment(
    enrichment,
    min_enrichment=CALIBRATION_MIN_ENRICHMENT,
    default_min_reads=1,
):
    """Derive ``(tiers, base_threshold)`` from the 10-class capped enrichment array.

    Classes below ``min_enrichment`` are omitted and ``base_threshold`` is set
    to ``np.inf`` so unenriched match classes are skipped altogether. Within
    each mismatch track (0-mm and 1-mm), only tiers that strictly lower the
    fold threshold over shorter prefixes are emitted, matching
    :meth:`AdapterSiteProvider._tier_of`'s lowest-fold rule.
    """
    tiers = []
    for specs, max_mm in ((_EXACT_CLASS_SPEC, 0), (_MM1_CLASS_SPEC, 1)):
        best_fold = np.inf
        for class_idx, min_len in specs:
            rule = _enrichment_to_rule(
                float(enrichment[class_idx]),
                class_idx in _LONG_CLASSES,
                min_enrichment,
                default_min_reads,
            )
            if rule is None:
                continue
            fold, mr = rule
            if fold < best_fold:
                tiers.append((min_len, max_mm, fold, mr))
                best_fold = fold
    return normalize_tiers(tiers), float(np.inf)


@dataclass(frozen=True)
class CalibrationResult:
    """Empirical per-class artifact enrichment and the calibrated tiers derived from it."""

    enrichment_capped: np.ndarray
    enrichment_raw: np.ndarray
    sites: np.ndarray
    cap: float
    tiers: tuple
    base_threshold: float

    def format_report(self):
        """Human-readable summary of per-class enrichment and calibrated tiers."""
        lines = [f"Calibrated adapter tiers (cap={self.cap:.4g}): {format_tiers(self.tiers) or '(none; track clean)'}"]
        parts = []
        for name, ec, er, n in zip(
            CALIBRATION_CLASSES, self.enrichment_capped, self.enrichment_raw, self.sites
        ):
            if n == 0:
                continue
            ec_s = f"{ec:.2f}x" if np.isfinite(ec) else "nan"
            er_s = f"{er:.2f}x" if np.isfinite(er) else "nan"
            parts.append(f"{name}={ec_s} (raw {er_s}, n={int(n):,})")
        lines.append("  Per-class enrichment: " + ", ".join(parts))
        return "\n".join(lines)


def _provider_tables_for_chrom(provider, chrom, length):
    """``[(strand, {"starts": int64, "lengths": int8})]`` for a whole chromosome."""
    return _provider_tables_for_region(provider, chrom, 0, length, STRANDS)


def _provider_tables_for_region(provider, chrom, start, end, strands):
    """``[(strand, {"starts": int64, "lengths": int8})]`` for windows starting in ``[start, end)``."""
    cache = getattr(provider, "_site_cache", None)
    if cache is not None and cache.has(chrom):
        return cache.region(chrom, int(start), int(end), strands)
    found = provider._candidates(chrom, int(start), int(end), strands)
    return [(s, {"starts": found[s][0], "lengths": found[s][1]}) for s in strands]


def calibrate_adapter(
    provider,
    in_bw_fnames,
    chrom_sizes,
    source=10,
    chrom_workers=1,
    numba_threads=1,
    min_enrichment=CALIBRATION_MIN_ENRICHMENT,
    default_min_reads=1,
    chunk_size=CALIBRATION_CHUNK_SIZE,
    verbose=False,
):
    """Measure per-class enrichment on ``in_bw_fnames`` and return ``(calibrated_provider, result)``.

    Streams bigWigs in ``chunk_size`` pieces (default 16 Mb) so peak memory stays
    bounded regardless of chromosome length or worker count, and reuses
    ``provider``'s site cache (populating any missing chromosomes once so
    subsequent correction hits the cache).
    """
    chrom_sizes = [(c, int(n)) for c, n in chrom_sizes]
    chroms = [c for c, _ in chrom_sizes]
    provider.prepare_site_cache(chroms, verbose=verbose)

    read_jobs = max(1, int(numba_threads or 1))
    workers = max(1, min(int(chrom_workers or 1), len(chrom_sizes) or 1))
    strands = STRANDS if provider.both_strands else ("+",)
    k_len = len(provider.adapter)
    src = int(source)
    piece = int(chunk_size) if chunk_size else (1 << 60)

    # Pass 1: estimate per-site cap from subsampled nonzero values (streamed in chunks).
    def _sample_nz(item):
        chrom, length = item
        out = []
        for s in strands:
            for lo in range(0, length, piece):
                hi = min(length, lo + piece)
                v = read_chrom_values(in_bw_fnames[s], chrom, n_jobs=read_jobs, start=lo, end=hi)
                if s == "-":
                    np.abs(v, out=v)
                nz = v[v > 0]
                if nz.size:
                    out.append(nz[:: max(1, nz.size // 10_000)] if nz.size > 10_000 else nz)
        return out

    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            nested = list(pool.map(_sample_nz, chrom_sizes))
    else:
        nested = [_sample_nz(item) for item in chrom_sizes]
    samples = [arr for sub in nested for arr in sub]
    cap = (
        float(max(CALIBRATION_CAP_MIN, np.quantile(np.concatenate(samples), CALIBRATION_CAP_QUANTILE)))
        if samples
        else float(CALIBRATION_CAP_MIN)
    )

    # Pass 2: accumulate raw & capped artifact/flank sums per match class in chunks.
    def _chrom_sums(item):
        chrom, length = item
        sv = np.zeros(len(CALIBRATION_CLASSES), dtype=np.float64)
        sm = np.zeros(len(CALIBRATION_CLASSES), dtype=np.float64)
        svc = np.zeros(len(CALIBRATION_CLASSES), dtype=np.float64)
        smc = np.zeros(len(CALIBRATION_CLASSES), dtype=np.float64)
        cnt = np.zeros(len(CALIBRATION_CLASSES), dtype=np.int64)
        for lo in range(0, length, piece):
            hi = min(length, lo + piece)
            sig_lo = max(0, lo - src)
            sig_hi = min(length, hi + src)
            for s in strands:
                # Select sites whose anchor falls in [lo, hi) (partitioning the chrom exactly).
                w_lo = lo if s == "+" else max(0, lo - k_len)
                w_hi = hi if s == "+" else max(0, hi - k_len)
                if w_hi <= w_lo:
                    continue
                tables = _provider_tables_for_region(provider, chrom, w_lo, w_hi, (s,))
                cols = dict(tables)[s]
                starts = cols["starts"].astype(np.int64, copy=False)
                if starts.size == 0:
                    continue
                anchors = starts if s == "+" else starts + k_len
                cls = adapter_class_ids(cols["lengths"])
                sig = read_chrom_values(in_bw_fnames[s], chrom, n_jobs=read_jobs, start=sig_lo, end=sig_hi)
                if s == "-":
                    np.abs(sig, out=sig)
                a_sv, a_sm, a_svc, a_smc, a_cnt = adapter_class_sums(
                    sig, anchors - sig_lo, cls, src, 1 if s == "+" else 0, cap
                )
                sv += a_sv
                sm += a_sm
                svc += a_svc
                smc += a_smc
                cnt += a_cnt
        return sv, sm, svc, smc, cnt

    from numba import config as numba_config, get_num_threads, set_num_threads

    prev_threads = get_num_threads()
    set_num_threads(min(read_jobs, numba_config.NUMBA_NUM_THREADS))
    try:
        if workers > 1:
            with ThreadPoolExecutor(workers) as pool:
                parts = list(pool.map(_chrom_sums, chrom_sizes))
        else:
            parts = [_chrom_sums(item) for item in chrom_sizes]
    finally:
        set_num_threads(prev_threads)

    sv = sum((p[0] for p in parts), np.zeros(len(CALIBRATION_CLASSES), dtype=np.float64))
    sm = sum((p[1] for p in parts), np.zeros(len(CALIBRATION_CLASSES), dtype=np.float64))
    svc = sum((p[2] for p in parts), np.zeros(len(CALIBRATION_CLASSES), dtype=np.float64))
    smc = sum((p[3] for p in parts), np.zeros(len(CALIBRATION_CLASSES), dtype=np.float64))
    cnt = sum((p[4] for p in parts), np.zeros(len(CALIBRATION_CLASSES), dtype=np.int64))

    enr_cap = np.where(smc > 0, svc / np.where(smc > 0, smc, 1.0), np.nan)
    enr_raw = np.where(sm > 0, sv / np.where(sm > 0, sm, 1.0), np.nan)

    # Rare long classes (>= 8 bp) with tiny background inherit pooled >= 8 ratio.
    # Require >= CALIBRATION_MIN_BG expected background and a >= 3-sigma excess
    # above background before activating a class, so small-sample noise on tiny
    # or clean tracks never triggers spurious tiers.
    ge8_v = float(sum(svc[i] for i in _LONG_CLASSES))
    ge8_m = float(sum(smc[i] for i in _LONG_CLASSES))
    enr_ge8 = (
        ge8_v / ge8_m
        if ge8_m >= CALIBRATION_MIN_BG and ge8_v >= ge8_m + 3.0 * np.sqrt(ge8_m)
        else np.nan
    )
    enr_policy = np.full(len(CALIBRATION_CLASSES), np.nan, dtype=np.float64)
    for i in range(len(CALIBRATION_CLASSES)):
        if smc[i] >= CALIBRATION_MIN_BG:
            if svc[i] >= smc[i] + 3.0 * np.sqrt(smc[i]):
                enr_policy[i] = enr_cap[i]
        elif i in _LONG_CLASSES and np.isfinite(enr_ge8):
            enr_policy[i] = enr_ge8

    tiers, base_thr = calibrate_tiers_from_enrichment(
        enr_policy, min_enrichment=min_enrichment, default_min_reads=default_min_reads
    )
    calibrated = AdapterSiteProvider(
        provider.fasta_fname,
        provider.adapter,
        min_match=provider.min_match,
        tiers=tiers,
        threshold=base_thr,
        base_min_reads=provider.base_min_reads,
        both_strands=provider.both_strands,
        site_cache_dir=provider.site_cache_dir,
    )
    result = CalibrationResult(
        enrichment_capped=enr_cap,
        enrichment_raw=enr_raw,
        sites=cnt,
        cap=cap,
        tiers=tiers,
        base_threshold=base_thr,
    )
    return calibrated, result
