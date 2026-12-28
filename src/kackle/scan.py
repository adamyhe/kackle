"""``kackle-scan``: find which adapter or primer, if any, causes k-mer spike artifacts.

The artifact kackle corrects comes from primer mispriming on look-alikes of an
adapter inside real fragments: reads end on the base just before the
look-alike (the artifact base), and the look-alike reads, in RNA sense, as the
adapter's 5' end (see :mod:`kackle.adapter`). For data whose adapter isn't
known, this scans a track for that signature, two ways at once:

1. **Every k-mer** (default k = 5, all 4^k, RNA sense, starting at p), with no
   candidate list: for each offset d in [-D, D], the summed signal at p + d,
   and the summed local background of each site (the mean signal over bases
   20..50 away on both sides of the artifact base p - 1). ``ratio = signal /
   background``; ``z`` is log2 ratio against all k-mers at the same offset
   (median / MAD). A mispriming adapter's 5' k-mer stands far out at d = -1.
2. **Candidates** (bundled: fastp's known adapters and the 3' adapters of the
   nascent-RNA protocols, each forward and reverse-complemented): the same
   sums split by the exact length L of the candidate prefix that matches at p.
   A causal adapter's ratio keeps rising with L (PRO-seq with TruSeq small-RNA
   adapters: ~3x at TGG, ~75x at TGGAA, ~2000x at 11 bases); a chance k-mer hit
   falls away past k. Leading Ns in a candidate (a junction UMI) move its
   artifact base that many bases upstream.

Pooled sums can be made by one very highly covered locus, or by sequence
context that enriches a candidate the same at every match length. So the scan
also computes them with each site's artifact-base value and background mean
capped (:func:`signal_cap`), a bootstrap interval over sites matching at least
``DEEP_LEN`` bases, and the rise of the capped ratio from 3 to ``DEEP_LEN``
matching bases; the call needs these too (:func:`check_candidate`).

Candidates are also scored against the other strand's signal ("opposite"),
which catches swapped strand labels. (The opposite k-mer table only mirrors the
same-strand one: k-mer K at offset d there is revcomp(K) at offset k - 1 - d
here, so it isn't computed.)

How it runs, per chromosome: site detection reads only the sequence and gives
each position one code, the deepest node it reaches in a tree of every k-mer
and every candidate prefix (:func:`kackle.computation.scan_site_codes`). Then
only the signal's nonzero bases are visited, each scattered into the sums of
every site that reads it (:func:`kackle.computation.scan_nonzero`); PRO-seq
tracks are ~0.5% nonzero. bigWigs are read piecewise into nonzero (position,
value) arrays, both strands at once, a chromosome ahead of the scan. With
``--genome-cache`` the sequence is kept 2-bit packed (:class:`GenomeCache`), so
later runs skip parsing the FASTA.
"""

import argparse
import hashlib
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib import resources

import numpy as np

from kackle.bigwig import bigwig_chrom_sizes, read_chrom_values
from kackle.cli_common import KackleArgumentFormatter, intersect_ordered, read_chrom_sizes
from kackle.computation import (
    revcomp_codes,
    scan_bootstrap,
    scan_hot_excess,
    scan_nonzero,
    scan_profile,
    scan_select_sites,
    scan_site_codes,
    scan_site_counts,
    scan_window_sweep,
    unpack_codes,
)
from kackle.motifs import _BASE_CODES, _sequence_codes, open_fasta
from kackle.site_cache import GenomeCache

#: Background window: bases this far from the artifact base, on both sides.
FLANK_IN, FLANK_OUT = 20, 50
BG_OFFSETS = np.concatenate(
    [np.arange(-FLANK_OUT, -FLANK_IN + 1), np.arange(FLANK_IN, FLANK_OUT + 1)]
).astype(np.int64)
MARGIN = FLANK_OUT + 2
#: Metaplot offsets around the artifact base (the scan's whole view, so the site
#: set is unchanged) and the exact-match-length classes drawn, ``(lo, hi)``
#: inclusive, ``None`` = to the end of the prefix.
PROFILE_OFFSETS = np.arange(-FLANK_OUT, FLANK_OUT + 1, dtype=np.int64)
METAPLOT_CLASSES = ((3, 3), (4, 4), (5, 5), (6, 7), (8, None))
#: Bundled candidate lists (``kackle/data``).
DEFAULT_CANDIDATE_FILES = ("fastp_adapters.tsv", "nascent_adapters.tsv")
#: Heuristic call, raw sums: a candidate's k-mer z, and its ratio over sites
#: matching at least 5 bases, must reach these, and the ratio must not fall
#: from 5 to 8 matching bases.
CALL_MIN_Z = 6.0
CALL_MIN_RATIO = 5.0
#: Robust checks, at sites matching at least ``DEEP_LEN`` bases, with each
#: site's artifact-base value and background mean capped (see
#: :func:`signal_cap`): the capped ratio, the lower end of its bootstrap 95%
#: interval, and the rise (capped ratio there / capped ratio at exactly 3
#: matching bases) must reach these.
DEEP_LEN = 8
CALL_MIN_CAPPED = 5.0
CALL_MIN_CI_LOWER = 3.0
CALL_MIN_RISE = 3.0
#: Leading homopolymer run length at which robust checks also require
#: enrichment to hold up and rise past the homopolymer (at >= H + 1 bases by
#: at least ``HOMOPOLYMER_MIN_PAST_RISE`` over exact length H), separating
#: sequence-specific mispriming from genomic poly-A/T tract effects.
HOMOPOLYMER_PREFIX_MIN = 5
HOMOPOLYMER_MIN_PAST_RISE = 1.5
#: Per-site cap: this quantile of the nonzero per-base signal values and
#: background-window means, pooled over both strands and all positions.
CAP_QUANTILE = 0.999
#: Bootstrap replicates (Poisson weights per site) for the interval.
BOOTSTRAP_REPS = 200
#: Log2 histogram for the cap quantile: bins per octave and range (2^-40..2^40).
CAP_BINS_PER_OCTAVE = 64
CAP_BIN_LO = -40 * CAP_BINS_PER_OCTAVE
CAP_N_BINS = 80 * CAP_BINS_PER_OCTAVE

_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def revcomp(seq):
    return seq[::-1].translate(_COMPLEMENT)


def kmer_str(code, k):
    return "".join("ACGT"[(code >> (2 * (k - 1 - i))) & 3] for i in range(k))


def kmer_code(seq):
    code = 0
    for base in seq:
        code = code * 4 + "ACGT".index(base)
    return code


def homopolymer_prefix_len(seq):
    """Length of the leading single-base homopolymer run in ``seq``."""
    if not seq:
        return 0
    first = seq[0]
    h = 1
    while h < len(seq) and seq[h] == first:
        h += 1
    return h


@dataclass(frozen=True)
class Candidate:
    """A distinct candidate: ``skip`` leading Ns, then ``prefix`` (A/C/G/T, >= 3 bases)."""

    skip: int
    prefix: str
    names: tuple = ()

    @property
    def label(self):
        return "N" * self.skip + self.prefix


def _read_tsv(lines):
    for line in lines:
        if line.strip() and not line.startswith("#"):
            seq, _, name = line.rstrip("\r\n").partition("\t")
            # fastp merges aliases as ">a | >b"; keep the distinct names.
            aliases = dict.fromkeys(a.strip().lstrip(">").strip() for a in name.split("|"))
            name = " | ".join(a for a in aliases if a)
            yield seq.strip(), name or seq.strip()


def read_candidates(paths=(), extra=(), max_len=16, defaults=True):
    """Distinct candidates from TSV files (``sequence<TAB>name``) and ``SEQ[=NAME]`` strings.

    Each adapter gives its first ``max_len`` bases after any leading Ns and,
    when it has no leading Ns, its reverse complement's. Sequence stops at an
    internal N. Duplicates merge, keeping every name.
    """
    named = []
    if defaults:
        for fname in DEFAULT_CANDIDATE_FILES:
            text = resources.files("kackle").joinpath("data", fname).read_text()
            named.extend(_read_tsv(text.splitlines()))
    for path in paths:
        with open(path) as fh:
            named.extend(_read_tsv(fh))
    for item in extra:
        seq, _, name = item.partition("=")
        named.append((seq, name or seq))
    groups = {}
    for seq, name in named:
        seq = seq.upper().replace("U", "T")
        core = seq.lstrip("N")
        skip = len(seq) - len(core)
        core = core.split("N", 1)[0]
        if len(core) < 3 or set(core) - set("ACGT"):
            raise ValueError(f"candidate {name!r} ({seq}): needs >= 3 A/C/G/T bases after leading Ns")
        groups.setdefault((skip, core[:max_len]), []).append(f"{name} [fwd]")
        if skip == 0:
            groups.setdefault((0, revcomp(core)[:max_len]), []).append(f"{name} [rc]")
    return [Candidate(skip, prefix, tuple(names)) for (skip, prefix), names in groups.items()]


@dataclass
class SiteTree:
    """Every string of length 3..k, plus each candidate prefix below; see :func:`site_tree`."""

    child: np.ndarray  # (n_nodes, 4) int32, -1 = none
    start3: np.ndarray  # (64,) int32: depth-3 node by 3-mer code
    parent: np.ndarray  # (n_nodes,) int64, -1 at depth 3; parents precede children
    node_kmer: np.ndarray  # (n_nodes,) int64: k-mer code of the node's depth-k ancestor, -1 above k
    paths: list  # per candidate: node of its first L bases, L = 3..len(prefix)
    skips: np.ndarray  # distinct candidate skips
    skip_index: list  # per candidate: index into ``skips``
    #: (n_nodes,) int32: index among the nodes of the subtrees of candidate
    #: prefixes of ``DEEP_LEN`` bases (whose sites are bootstrapped), else -1.
    deep: np.ndarray = None
    deep_parent: np.ndarray = None  # (n_deep,) int64: parent's deep index, -1 at depth DEEP_LEN

    @property
    def n_deep(self):
        return self.deep_parent.shape[0]

    @property
    def n_nodes(self):
        return self.child.shape[0]


def site_tree(candidates, k, max_len):
    """Build the :class:`SiteTree` for k-mers of length ``k`` and ``candidates``.

    Candidate prefixes are inserted in sorted order, so node ids depend only on
    k and the set of prefixes.
    """
    if k < 3:
        raise ValueError("k must be at least 3")
    if max_len < k:
        raise ValueError("max_len must be at least k")
    child, parent, depth, code = [], [], [], []

    def new(par, d, c):
        child.append([-1] * 4)
        parent.append(par)
        depth.append(d)
        code.append(c)
        return len(child) - 1

    start3 = np.array([new(-1, 3, f3) for f3 in range(64)], np.int32)
    level = list(range(64))
    for d in range(4, k + 1):
        nxt = []
        for v in level:
            for c in range(4):
                child[v][c] = new(v, d, code[v] * 4 + c)
                nxt.append(child[v][c])
        level = nxt

    def walk(seq, grow):
        codes = ["ACGT".index(b) for b in seq]
        node = int(start3[codes[0] * 16 + codes[1] * 4 + codes[2]])
        path = [node]
        for d, c in enumerate(codes[3:], start=4):
            if child[node][c] < 0:
                if not grow:
                    raise KeyError(seq)
                child[node][c] = new(node, d, -1)
            node = child[node][c]
            path.append(node)
        return path

    for prefix in sorted({c.prefix for c in candidates}):
        walk(prefix, True)
    skips = sorted({c.skip for c in candidates}) or [0]
    node_kmer = np.array([c if d == k else -1 for c, d in zip(code, depth)], np.int64)
    for v in range(len(parent)):
        if depth[v] > k:
            node_kmer[v] = node_kmer[parent[v]]
    paths = [walk(c.prefix, False) for c in candidates]
    in_deep = np.zeros(len(parent), bool)
    for path in paths:
        if len(path) > DEEP_LEN - 3:
            in_deep[path[DEEP_LEN - 3]] = True
    for v in range(len(parent)):  # parents precede children
        if parent[v] >= 0 and in_deep[parent[v]]:
            in_deep[v] = True
    deep = np.full(len(parent), -1, np.int32)
    deep[in_deep] = np.arange(int(in_deep.sum()), dtype=np.int32)
    deep_nodes = np.flatnonzero(in_deep)
    deep_parent = np.array([deep[parent[v]] if parent[v] >= 0 else -1 for v in deep_nodes], np.int64)
    return SiteTree(
        child=np.array(child, np.int32).reshape(-1, 4),
        start3=start3,
        parent=np.array(parent, np.int64),
        node_kmer=node_kmer,
        paths=paths,
        skips=np.array(skips, np.int64),
        skip_index=[skips.index(c.skip) for c in candidates],
        deep=deep,
        deep_parent=deep_parent,
    )


def up_the_tree(x, parent):
    """Sums by deepest node -> sums over each node's subtree (last axis = node)."""
    x = np.array(x, copy=True)
    for v in range(len(parent) - 1, -1, -1):
        if parent[v] >= 0:
            x[..., parent[v]] += x[..., v]
    return x


def read_nonzero(bw_fname, chrom, length, piece=1 << 24, n_jobs=2):
    """``(positions, |values|)`` of a bigWig chromosome's nonzero bases.

    Reads ``piece`` bases at a time (0 = all at once), so only one piece is
    ever dense: memory follows the nonzero bases, not the chromosome length.
    """
    piece = piece or length
    pos, val = [np.zeros(0, np.int64)], [np.zeros(0, np.float32)]
    for lo in range(0, length, piece):
        v = read_chrom_values(bw_fname, chrom, n_jobs=n_jobs, start=lo, end=min(length, lo + piece))
        i = np.flatnonzero(v)
        pos.append(i + lo)
        val.append(np.abs(v[i]).astype(np.float32))
    return np.concatenate(pos), np.concatenate(val)


def _cumsum0(vals):
    """Cumulative sums with a leading 0 (float64), for window sums over sparse tracks."""
    out = np.zeros(vals.shape[0] + 1)
    np.cumsum(vals, dtype=np.float64, out=out[1:])
    return out


def cap_histogram_add(hist, nz, vals, n, n_blocks):
    """Add a sparse track to the cap histogram (log2 bins, ``CAP_*``).

    Counts its nonzero values (artifact-base candidates) and the nonzero
    background-window means at every position at least ``FLANK_OUT`` from the
    chromosome ends (:func:`kackle.computation.scan_window_sweep`).
    """
    v = vals[vals > 0].astype(np.float64)
    if v.size:
        j = np.floor(np.log2(v) * CAP_BINS_PER_OCTAVE).astype(np.int64) - CAP_BIN_LO
        hist += np.bincount(np.clip(j, 0, CAP_N_BINS - 1), minlength=CAP_N_BINS)
    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0)
    scan_window_sweep(nz, _cumsum0(vals), FLANK_OUT, n - FLANK_OUT, FLANK_IN, FLANK_OUT, 0.0, hist,
                      CAP_BIN_LO, float(CAP_BINS_PER_OCTAVE), n_blocks, empty_i, empty_f)


def hist_quantile(hist, q):
    """The ``q`` quantile of the values in a ``CAP_*`` log2 histogram (geometric within a bin)."""
    total = hist.sum()
    if total == 0:
        return 0.0
    cum = np.cumsum(hist)
    j = int(np.searchsorted(cum, q * total, side="left"))
    j = min(j, hist.size - 1)
    below = cum[j - 1] if j else 0
    frac = (q * total - below) / hist[j] if hist[j] else 0.0
    return float(2.0 ** ((j + CAP_BIN_LO + min(max(frac, 0.0), 1.0)) / CAP_BINS_PER_OCTAVE))


def signal_cap(pl_bw, mn_bw, chroms, quantile=CAP_QUANTILE, read_piece=1 << 24, read_jobs=2, verbose=False):
    """The per-site cap: the ``quantile`` of nonzero per-base values and background means.

    Pools both strands' nonzero signal values and nonzero background-window
    means (the mean over bases 20..50 away on both sides) at every position,
    i.e. the values a random site's artifact base and background take; it's the
    same for every candidate, k-mer and orientation. One pass over the bigWigs,
    a chromosome ahead, keeping only a log2 histogram (``CAP_BINS_PER_OCTAVE``
    bins per octave, so within ~1% of the exact quantile).
    """
    from numba import get_num_threads

    n_blocks = 4 * get_num_threads()
    hist = np.zeros(CAP_N_BINS, np.int64)

    strand_pool = ThreadPoolExecutor(2)

    def read(item):
        chrom, length = item
        futures = [strand_pool.submit(read_nonzero, path, chrom, length, read_piece, read_jobs)
                   for path in (pl_bw, mn_bw)]
        return length, [f.result() for f in futures]

    t0 = time.time()
    with strand_pool, ThreadPoolExecutor(1) as prefetch:
        nxt = prefetch.submit(read, chroms[0]) if chroms else None
        for ci in range(len(chroms)):
            length, tracks = nxt.result()
            nxt = prefetch.submit(read, chroms[ci + 1]) if ci + 1 < len(chroms) else None
            for nz, vals in tracks:
                cap_histogram_add(hist, nz, vals, length, n_blocks)
            if verbose:
                print(f"{chroms[ci][0]} cap pass ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    return hist_quantile(hist, quantile)


def boot_key(seed, chrom, strand):
    """Key of one sequence strand's bootstrap weights (see :func:`kackle.computation.scan_bootstrap`)."""
    digest = hashlib.blake2b(f"kackle-scan\0{seed}\0{chrom}\0{strand}".encode(), digest_size=8).digest()
    return np.uint64(int.from_bytes(digest, "little"))


@dataclass
class ScanResult:
    """Genome-wide sums from :func:`scan_bigwigs`.

    k-mer arrays are for the same orientation (signal from the strand whose
    sequence is read). Candidate arrays are ``(2, n_candidates, max_len + 1)``,
    orientation 0 = same, 1 = opposite, by exact matching length L (index L,
    3..len(prefix); the last counts sites matching the whole prefix).
    """

    k: int
    offsets: np.ndarray
    candidates: list
    chroms: list
    kmer_signal: np.ndarray  # (4^k, n_offsets)
    kmer_background: np.ndarray  # (4^k,)
    kmer_sites: np.ndarray  # (4^k,)
    cand_signal: np.ndarray
    cand_background: np.ndarray
    cand_sites: np.ndarray
    timings: dict = field(default_factory=dict)
    #: With ``profile=True``: ``(2, n_candidates, max_len + 1, len(PROFILE_OFFSETS))``,
    #: summed signal at each offset from the artifact base, by exact matching length.
    cand_profile: np.ndarray = None
    #: Per-site cap (artifact-base value and background mean); NaN = none, and
    #: then the capped sums equal the raw ones.
    cap: float = np.nan
    kmer_signal_capped: np.ndarray = None
    kmer_background_capped: np.ndarray = None
    cand_signal_capped: np.ndarray = None
    cand_background_capped: np.ndarray = None
    #: ``(n_reps, 2, n_candidates)``: Poisson-bootstrap replicates of the capped
    #: signal and background sums over sites matching at least ``DEEP_LEN``
    #: bases (NaN for shorter candidates); ``n_reps`` = 0 without a bootstrap.
    cand_boot_signal: np.ndarray = None
    cand_boot_background: np.ndarray = None


def scan_bigwigs(
    pl_bw,
    mn_bw,
    fasta_fname,
    chroms,
    candidates,
    k=5,
    max_offset=8,
    max_len=16,
    genome_cache_dir=None,
    read_piece=1 << 24,
    read_jobs=2,
    verbose=False,
    profile=False,
    cap_quantile=CAP_QUANTILE,
    cap=None,
    bootstrap=BOOTSTRAP_REPS,
    seed=0,
):
    """Scan a strand pair over ``chroms`` (``[(chrom, size)]``); returns a :class:`ScanResult`.

    ``profile`` also sums the signal at every offset in ``PROFILE_OFFSETS``
    around each candidate site, for metaplots (one more pass over the nonzero
    bases per strand pair).

    Capped sums: each site's artifact-base value and background mean capped at
    ``cap``, by default the ``cap_quantile`` of :func:`signal_cap` (a first
    pass over the bigWigs); ``cap_quantile`` 0 and no ``cap`` = no capping.
    They are the raw sums minus what capping takes off, which comes only from
    the bases (signal) and positions (background means) above the cap
    (:func:`kackle.computation.scan_hot_excess`), so they cost no per-site
    storage. ``bootstrap`` replicates (0 = none) of the capped sums over sites
    matching at least ``DEEP_LEN`` bases of a candidate, which are few, give
    its interval (:func:`kackle.computation.scan_bootstrap`, weights keyed by
    ``seed``).
    """
    from numba import get_num_threads

    offsets = np.arange(-max_offset, max_offset + 1, dtype=np.int64)
    tree = site_tree(candidates, k, max_len)
    n_nodes = tree.n_nodes
    site_dtype = np.uint16 if n_nodes < (1 << 16) - 1 else np.uint32
    none = np.iinfo(site_dtype).max
    n_kmer = 1 << (2 * k)
    n_blocks = 4 * get_num_threads()
    cache = GenomeCache(genome_cache_dir, fasta_fname) if genome_cache_dir else None
    fasta = open_fasta(fasta_fname)

    kart = np.zeros((n_kmer, offsets.size))
    kbg = np.zeros(n_kmer)
    dart = np.zeros((2, tree.skips.size, n_nodes))
    dbg = np.zeros_like(dart)
    dn = np.zeros(n_nodes, np.int64)
    # Profiles get one block per thread: they are PROFILE_OFFSETS times wider.
    dprof = np.zeros((2, tree.skips.size, PROFILE_OFFSETS.size, n_nodes)) if profile else None
    n_prof_blocks = get_num_threads()
    # Main-thread stages; reads run a chromosome ahead and are timed separately.
    clock = dict.fromkeys(("waiting for reads", "site detection", "genome cache write", "scan"), 0.0)
    io_clock = {"genome read": 0.0, "bigWig read": 0.0}
    n_cached = 0
    strand_pool = ThreadPoolExecutor(2)

    def read_strand(path, chrom, length):
        t = time.time()
        return read_nonzero(path, chrom, length, read_piece, read_jobs), time.time() - t

    def prepare(chrom):
        """One chromosome's genome and both strands' nonzero signal (prefetch thread)."""
        t = time.time()
        genome = cache.load(chrom) if cache is not None else None
        if genome is None:
            genome = _sequence_codes(str(fasta[chrom][:]))
            length = genome.shape[0]
        else:
            length = genome[2]
        io_clock["genome read"] += time.time() - t
        futures = {s: strand_pool.submit(read_strand, path, chrom, length) for s, path in (("+", pl_bw), ("-", mn_bw))}
        tracks = {}
        for s, future in futures.items():
            tracks[s], dt = future.result()
            io_clock["bigWig read"] += dt / 2  # the strands are read at once
        return genome, length, tracks

    names = [chrom for chrom, _ in chroms]
    t0 = time.time()
    if cap is None:
        cap = signal_cap(pl_bw, mn_bw, chroms, cap_quantile, read_piece, read_jobs, verbose) if cap_quantile > 0 else 0.0
        clock["cap pass"] = time.time() - t0
    cap = float(cap) if cap and cap > 0 else 0.0
    kart_x = np.zeros_like(kart)
    kbg_x = np.zeros_like(kbg)
    dart_x = np.zeros_like(dart)
    dbg_x = np.zeros_like(dbg)
    n_reps = int(bootstrap) if tree.n_deep else 0
    boot_art = np.zeros((n_reps, 2, tree.skips.size, tree.n_deep))
    boot_bg = np.zeros_like(boot_art)
    empty_i, empty_f, empty_hist = np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64)
    clock["capped sums and bootstrap"] = 0.0
    with ThreadPoolExecutor(1) as prefetch:
        nxt = prefetch.submit(prepare, names[0]) if names else None
        for ci, chrom in enumerate(names):
            t = time.time()
            genome, n, tracks = nxt.result()
            clock["waiting for reads"] += time.time() - t
            # One chromosome ahead: its sparse signal (and packed genome) are
            # small, so only the current chromosome's site arrays are dense.
            nxt = prefetch.submit(prepare, names[ci + 1]) if ci + 1 < len(names) else None
            t = time.time()
            fresh = not isinstance(genome, tuple)
            if fresh:
                codes = genome
            else:
                codes = np.empty(n, np.uint8)
                unpack_codes(genome[0], genome[1], codes)
                n_cached += 1
            del genome
            sites = {"+": np.empty(n, site_dtype), "-": np.empty(n, site_dtype)}
            scan_site_codes(codes, tree.child, tree.start3, max_len, sites["+"], none)
            rc = np.empty(n, np.uint8)
            revcomp_codes(codes, rc)
            scan_site_codes(rc, tree.child, tree.start3, max_len, sites["-"], none)
            del rc
            clock["site detection"] += time.time() - t
            if fresh and cache is not None:
                t = time.time()
                cache.store(chrom, codes)
                clock["genome cache write"] += time.time() - t
            del codes
            lo = MARGIN + max(0, -int(offsets.min()), int(tree.skips.max()))
            hi = n - MARGIN - max(k, max_len, int(offsets.max()) + 1)
            t = time.time()
            for s in "+-":
                if hi > lo:
                    dn += scan_site_counts(sites[s], lo, hi, n_nodes, none, n_blocks).sum(0)
                for tr in "+-":
                    o = 0 if s == tr else 1
                    nz, vals = tracks[tr]
                    res = scan_nonzero(
                        nz, vals, n, s == "-", sites[s], tree.node_kmer, lo, hi, offsets,
                        tree.skips, BG_OFFSETS, n_kmer, n_nodes, none, n_blocks, o == 0,
                    )
                    if o == 0:
                        kart += res[0].sum(0)
                        kbg += res[1].sum(0)
                    dart[o] += res[2].sum(0)
                    dbg[o] += res[3].sum(0)
                    if profile:
                        dprof[o] += scan_profile(
                            nz, vals, n, s == "-", sites[s], lo, hi, tree.skips, PROFILE_OFFSETS,
                            n_nodes, none, n_prof_blocks,
                        ).sum(0)
            clock["scan"] += time.time() - t
            t = time.time()
            csums, hot = {}, {}
            for tr in "+-":
                nz, vals = tracks[tr]
                csums[tr] = _cumsum0(vals)
                hot[tr] = (empty_i, empty_f)
                if cap > 0:
                    args = (nz, csums[tr], 0, n, FLANK_IN, FLANK_OUT, cap, empty_hist, 0, 0.0, n_blocks)
                    count = scan_window_sweep(*args, empty_i, empty_f)
                    if count:
                        hot[tr] = (np.empty(count, np.int64), np.empty(count))
                        scan_window_sweep(*args, *hot[tr])
            for s in "+-":
                if n_reps:
                    deep_pos = scan_select_sites(sites[s], tree.deep, lo, hi, none, n_blocks)
                    other = "-" if s == "+" else "+"
                    scan_bootstrap(*tracks[s], csums[s], *tracks[other], csums[other], n, s == "-", deep_pos,
                                   sites[s], tree.deep, tree.skips, FLANK_IN, FLANK_OUT, cap,
                                   boot_key(seed, chrom, s), boot_art, boot_bg)
                for tr in "+-":
                    o = 0 if s == tr else 1
                    nz, vals = tracks[tr]
                    if cap > 0:
                        res = scan_hot_excess(
                            nz, vals, n, s == "-", sites[s], tree.node_kmer, lo, hi, offsets, tree.skips, cap,
                            *hot[tr], n_kmer, n_nodes, none, o == 0,
                        )
                        if o == 0:
                            kart_x += res[0]
                            kbg_x += res[1]
                        dart_x[o] += res[2]
                        dbg_x[o] += res[3]
            clock["capped sums and bootstrap"] += time.time() - t
            del tracks, sites, csums, hot
            if verbose:
                print(f"{chrom} done ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    strand_pool.shutdown()

    # Subtree totals give "matches at least L" (the node of the first L bases);
    # exact-length sums are differences along each candidate's path.
    def by_length(x):
        """Sums by deepest node ``(2, n_skip, ..., n_nodes)`` -> ``(2, n_candidates, max_len + 1, ...)``."""
        up = up_the_tree(x, tree.parent)
        out = np.zeros((2, len(candidates), max_len + 1) + up.shape[2:-1])
        for i, path in enumerate(tree.paths):
            si = tree.skip_index[i]
            for li, node in enumerate(path):
                out[:, i, li + 3] = up[:, si, ..., node]
                if li + 1 < len(path):
                    out[:, i, li + 3] -= up[:, si, ..., path[li + 1]]
        return out

    up_n = up_the_tree(dn, tree.parent)
    shape = (2, len(candidates), max_len + 1)
    cn = np.zeros(shape, np.int64)
    for i, path in enumerate(tree.paths):
        for li, node in enumerate(path):
            cn[:, i, li + 3] = up_n[node] - (up_n[path[li + 1]] if li + 1 < len(path) else 0)
    cart, cbg = by_length(dart), by_length(dbg)
    cprof = by_length(dprof) if profile else None
    # Capped = raw - what capping takes off (>= 0 up to rounding).
    cart_c = np.maximum(by_length(dart - dart_x), 0.0)
    cbg_c = np.maximum(by_length(dbg - dbg_x), 0.0)
    kart_c, kbg_c = np.maximum(kart - kart_x, 0.0), np.maximum(kbg - kbg_x, 0.0)
    # Bootstrap: subtree totals within the deep nodes, read at each candidate's
    # node of DEEP_LEN bases.
    for d in range(tree.n_deep - 1, -1, -1):
        pd_ = tree.deep_parent[d]
        if pd_ >= 0:
            boot_art[..., pd_] += boot_art[..., d]
            boot_bg[..., pd_] += boot_bg[..., d]
    bart = np.full((n_reps, 2, len(candidates)), np.nan)
    bbg = np.full_like(bart, np.nan)
    for i, path in enumerate(tree.paths):
        if len(path) > DEEP_LEN - 3:
            d = tree.deep[path[DEEP_LEN - 3]]
            bart[:, :, i] = boot_art[:, :, tree.skip_index[i], d]
            bbg[:, :, i] = boot_bg[:, :, tree.skip_index[i], d]
    # k-mer site counts: the subtree count of each depth-k node.
    is_kmer_node = (tree.node_kmer >= 0) & ((tree.parent < 0) | (tree.node_kmer[tree.parent] < 0))
    kn = np.zeros(n_kmer, np.int64)
    kn[tree.node_kmer[is_kmer_node]] = up_n[is_kmer_node]
    timings = {**clock, **{f"{key} (overlapped)": v for key, v in io_clock.items()}, "total": time.time() - t0}
    if cache is not None:
        timings["genome cache hits"] = n_cached
    return ScanResult(
        k=k, offsets=offsets, candidates=list(candidates), chroms=names,
        kmer_signal=kart, kmer_background=kbg, kmer_sites=kn,
        cand_signal=cart, cand_background=cbg, cand_sites=cn, timings=timings, cand_profile=cprof,
        cap=cap if cap > 0 else np.nan,
        kmer_signal_capped=kart_c, kmer_background_capped=kbg_c,
        cand_signal_capped=cart_c, cand_background_capped=cbg_c,
        cand_boot_signal=bart, cand_boot_background=bbg,
    )


def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def robust_z(log_ratio, ok):
    """z of each entry against the ``ok`` entries of its column (median / MAD)."""
    z = np.full(log_ratio.shape, np.nan)
    for j in range(log_ratio.shape[1]):
        x = log_ratio[ok[:, j], j]
        if x.size < 10:
            continue
        med = np.median(x)
        mad = 1.4826 * np.median(np.abs(x - med)) or 1e-9
        z[:, j] = (log_ratio[:, j] - med) / mad
    return z


def kmer_table(result, min_sites=1000, capped=False):
    """``(ratio, z)``, each ``(4^k, n_offsets)``; z only for k-mers with ``min_sites`` sites.

    ``capped``: from the capped sums (each site's values capped at ``result.cap``).
    """
    if capped:
        ratio = _ratio(result.kmer_signal_capped, result.kmer_background_capped[:, None])
    else:
        ratio = _ratio(result.kmer_signal, result.kmer_background[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log2(np.where(ratio > 0, ratio, np.nan))
    ok = (result.kmer_sites >= min_sites)[:, None] & np.isfinite(lr)
    return ratio, robust_z(lr, ok)


def _at_least(art, bg):
    """Ratios over sites matching at least L bases, from exact-length sums."""
    return _ratio(np.cumsum(art[::-1])[::-1], np.cumsum(bg[::-1])[::-1])


def candidate_table(result, min_sites=1000):
    """One dict per candidate and orientation, ranked by the 5' k-mer's z (raw sums).

    Raw statistics as before, plus their capped counterparts (``*_capped``),
    ``rise`` (capped ratio at >= ``DEEP_LEN`` bases / capped ratio at exactly
    3) and the bootstrap 95% interval of the capped ratio at >= ``DEEP_LEN``
    (``ci_lo``, ``ci_hi``; NaN without a bootstrap).
    """
    k, offsets = result.k, result.offsets
    ratio, z = kmer_table(result, min_sites)
    ratio_c, z_c = kmer_table(result, min_sites, capped=True)
    col = {int(d): j for j, d in enumerate(offsets)}
    boot = result.cand_boot_signal is not None and result.cand_boot_signal.shape[0] > 0
    rows = []
    for i, cand in enumerate(result.candidates):
        for o, orient in enumerate(("same", "opposite")):
            # Opposite orientation at offset -1 - skip is the same orientation's
            # reverse-complement k-mer at offset k + skip.
            kr = kz = krc = kzc = np.nan
            if len(cand.prefix) >= k:
                code = j = None
                if o == 0 and -1 - cand.skip in col:
                    code, j = kmer_code(cand.prefix[:k]), col[-1 - cand.skip]
                elif o == 1 and k + cand.skip in col:
                    code, j = kmer_code(revcomp(cand.prefix[:k])), col[k + cand.skip]
                if code is not None:
                    kr, kz, krc, kzc = ratio[code, j], z[code, j], ratio_c[code, j], z_c[code, j]
            art, bg = result.cand_signal[o, i], result.cand_background[o, i]
            art_c, bg_c = result.cand_signal_capped[o, i], result.cand_background_capped[o, i]
            at_least, at_least_c = _at_least(art, bg), _at_least(art_c, bg_c)
            by_length_c = _ratio(art_c, bg_c)
            n = len(cand.prefix)
            h = homopolymer_prefix_len(cand.prefix)
            capped_ge8 = at_least_c[DEEP_LEN] if n >= DEEP_LEN else np.nan
            capped_past_homopolymer = (
                at_least_c[h + 1] if h >= HOMOPOLYMER_PREFIX_MIN and h < n else np.nan
            )
            ci_lo = ci_hi = np.nan
            if boot and n >= DEEP_LEN:
                reps = _ratio(result.cand_boot_signal[:, o, i], result.cand_boot_background[:, o, i])
                if np.isfinite(reps).any():
                    ci_lo, ci_hi = np.nanquantile(reps, [0.025, 0.975])
            with np.errstate(divide="ignore", invalid="ignore"):
                rise = capped_ge8 / by_length_c[3] if by_length_c[3] > 0 else np.nan
            rows.append(dict(
                candidate=cand, orientation=orient, kmer=cand.prefix[:k], kmer_ratio=kr, kmer_z=kz,
                ratio_ge5=at_least[5] if n >= 5 else np.nan,
                ratio_ge8=at_least[8] if n >= 8 else np.nan,
                ratio_by_length=_ratio(art, bg), sites_by_length=result.cand_sites[o, i],
                kmer_ratio_capped=krc, kmer_z_capped=kzc,
                capped_ge5=at_least_c[5] if n >= 5 else np.nan, capped_ge8=capped_ge8,
                capped_by_length=by_length_c, rise=rise, ci_lo=ci_lo, ci_hi=ci_hi,
                homopolymer_len=h, capped_past_homopolymer=capped_past_homopolymer,
            ))
    rows.sort(key=lambda r: -np.nan_to_num(r["kmer_z"], nan=-np.inf))
    return rows


@dataclass(frozen=True)
class CallRule:
    """Thresholds of :func:`call_adapter` (0 turns a robust check off)."""

    min_z: float = CALL_MIN_Z
    min_ratio: float = CALL_MIN_RATIO
    min_capped: float = CALL_MIN_CAPPED
    min_ci_lower: float = CALL_MIN_CI_LOWER
    min_rise: float = CALL_MIN_RISE


def check_candidate(row, rule=CallRule(), robust=True):
    """Why a candidate row isn't called: a list of reasons, empty if it passes.

    Raw rule (pooled sums): 5' k-mer z >= ``min_z``, ratio at >= 5 matching
    bases >= ``min_ratio``, and no fall from >= 5 to >= 8. Robust checks, at
    >= ``DEEP_LEN`` matching bases with per-site capping: capped ratio >=
    ``min_capped`` (else one or a few hot loci made the pooled ratio),
    bootstrap 95% lower bound >= ``min_ci_lower``, and rise >= ``min_rise``
    (else the enrichment is flat across match lengths: sequence context, not
    mispriming). Candidates starting with a homopolymer run of at least
    ``HOMOPOLYMER_PREFIX_MIN`` bases (e.g. ``FlowCell1``'s 10-T spacer) must
    also hold up (capped ratio >= ``min_capped``) and rise past the homopolymer
    (at >= H + 1 bases) so genomic poly-A/T tracts are not miscalled as
    adapters. Candidates shorter than ``DEEP_LEN`` get the raw rule only; a
    missing interval (no bootstrap) skips its check. ``robust`` False: the raw
    rule only.
    """
    out = []
    z, ge5, ge8 = row["kmer_z"], row["ratio_ge5"], row["ratio_ge8"]
    if not z >= rule.min_z:
        out.append(f"k-mer z {z:.1f} < {rule.min_z:g}")
    if not ge5 >= rule.min_ratio:
        out.append(f"{ge5:.2f}x at >= 5 bases < {rule.min_ratio:g}")
    if np.isfinite(ge8) and ge8 < ge5:
        out.append(f"falls from {ge5:.2f}x (>= 5) to {ge8:.2f}x (>= 8)")
    if not robust or len(row["candidate"].prefix) < DEEP_LEN:
        return out
    c8, lo, rise = row["capped_ge8"], row["ci_lo"], row["rise"]
    if rule.min_capped > 0 and not c8 >= rule.min_capped:
        kind = "hot locus" if ge8 >= rule.min_capped else "weak"
        out.append(f"{kind}: capped ratio {c8:.2f} at >= {DEEP_LEN} bases (raw {ge8:.2f}) < {rule.min_capped:g}")
    if rule.min_ci_lower > 0 and np.isfinite(row["ci_hi"]) and not lo >= rule.min_ci_lower:
        out.append(f"uncertain: bootstrap 95% CI {lo:.2f}-{row['ci_hi']:.2f} at >= {DEEP_LEN} bases, "
                   f"lower bound < {rule.min_ci_lower:g}")
    if rule.min_rise > 0 and not rise >= rule.min_rise:
        out.append(f"flat across lengths: rise {rise:.2f} (capped >= {DEEP_LEN} / 3 bases) < {rule.min_rise:g}")
    prefix = row["candidate"].prefix
    h = row.get("homopolymer_len", homopolymer_prefix_len(prefix))
    if h >= HOMOPOLYMER_PREFIX_MIN:
        base = prefix[0]
        if h >= len(prefix):
            if rule.min_rise > 0:
                out.append(
                    f"homopolymer prefix ({h} {base}s): no sequence past homopolymer to separate from tract effect"
                )
        else:
            past = row.get("capped_past_homopolymer", np.nan)
            at_h = row["capped_by_length"][h] if h < len(row["capped_by_length"]) else np.nan
            if rule.min_capped > 0 and not past >= rule.min_capped:
                out.append(
                    f"homopolymer prefix ({h} {base}s): capped ratio {past:.2f} past homopolymer "
                    f"(>= {h + 1} bases) < {rule.min_capped:g}"
                )
            if rule.min_rise > 0 and np.isfinite(at_h) and at_h > 0 and not past >= HOMOPOLYMER_MIN_PAST_RISE * at_h:
                out.append(
                    f"homopolymer prefix ({h} {base}s): capped ratio does not rise past homopolymer "
                    f"({at_h:.2f} at {h} bases vs {past:.2f} at >= {h + 1}, "
                    f"ratio {past / at_h:.2f} < {HOMOPOLYMER_MIN_PAST_RISE:g})"
                )
    return out


def call_adapter(rows, rule=CallRule()):
    """The best-ranked candidate row that passes :func:`check_candidate`, else None.

    Rows are ranked by k-mer z, so only candidates with z >= ``min_z`` can pass;
    one that a hot locus put on top doesn't hide a causal adapter below it.
    """
    for r in rows:
        if not r["kmer_z"] >= rule.min_z:
            break
        if not check_candidate(r, rule):
            return r
    return None


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)


def distinct_top(rows, n):
    """The first ``n`` rows, merging runs that score the same; ``[(row, n_merged)]``.

    Such candidates differ only past where any site matches (e.g. index primers).
    """
    shown = []
    for r in rows:
        key = (r["orientation"], r["kmer"], round(float(np.nan_to_num(r["ratio_ge5"])), 6),
               round(float(np.nan_to_num(r["ratio_ge8"])), 6))
        if shown and shown[-1][0] == key:
            shown[-1][2] += 1
        elif len(shown) < n:
            shown.append([key, r, 0])
        else:
            break
    return [(r, similar) for _, r, similar in shown]


def metaplot_classes(prefix_len):
    """``METAPLOT_CLASSES`` clipped to a prefix: ``[(lo, hi, label)]``, hi inclusive."""
    out = []
    for lo, hi in METAPLOT_CLASSES:
        if lo > prefix_len:
            break
        hi = prefix_len if hi is None else min(hi, prefix_len)
        label = f"{lo}" if lo == hi else (f">={lo}" if hi == prefix_len else f"{lo}-{hi}")
        out.append((lo, hi, label))
    return out


def metaplot_profiles(result, index):
    """Mean signal per site around one candidate's sites: ``{orientation: [(label, n_sites, mean)]}``."""
    cand = result.candidates[index]
    out = {}
    for o, orient in enumerate(("same", "opposite")):
        lines = []
        for lo, hi, label in metaplot_classes(len(cand.prefix)):
            n_sites = int(result.cand_sites[o, index, lo:hi + 1].sum())
            total = result.cand_profile[o, index, lo:hi + 1].sum(0)
            lines.append((label, n_sites, total / n_sites if n_sites else np.full(total.shape, np.nan)))
        out[orient] = lines
    return out


#: Ordinal blue ramp (light to dark = shorter to longer matches).
_METAPLOT_COLORS = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")
#: Match-length classes with fewer sites are left off the plots (still in the TSV).
METAPLOT_MIN_SITES = 10


def write_metaplot_png(result, index, out_fname):
    """Two panels (signal on the same / opposite strand) around one candidate's sites."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    cand = result.candidates[index]
    x = PROFILE_OFFSETS
    profiles = metaplot_profiles(result, index)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
    for ax, orient in zip(axes, ("same", "opposite")):
        drawn = False
        for color, (label, n_sites, mean) in zip(_METAPLOT_COLORS, profiles[orient]):
            if n_sites < METAPLOT_MIN_SITES:
                continue
            y = np.where(mean > 0, mean, np.nan)
            ax.plot(x, y, color=color, linewidth=2, label=f"{label} bases ({n_sites:,} sites)")
            drawn = True
        ax.axvline(0, color="0.4", linestyle="--", linewidth=1)
        if cand.skip:
            ax.axvspan(0.5, cand.skip + 0.5, color="0.9", zorder=0, label=f"{cand.skip}-base UMI")
        if drawn:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if orient == "same":
                ax.legend(frameon=False, fontsize=8, title="Exact match", title_fontsize=8)
        else:
            ax.text(0.5, 0.5, f"No length class with {METAPLOT_MIN_SITES}+ sites",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"Signal on the {orient} strand", fontsize=10)
        ax.set_xlabel("Position relative to the artifact base (bp)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.92", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean signal per site")
    names = cand.names
    fig.suptitle(f"{cand.label}: {names[0]}" + (f" (+{len(names) - 1} more)" if len(names) > 1 else ""),
                 fontsize=11)
    fig.savefig(out_fname, dpi=150)
    plt.close(fig)
    return out_fname


def write_metaplots(result, rows, out_prefix, n_plots=3):
    """``PREFIX.metaplot.tsv`` and ``PREFIX.metaplot.<rank>.png`` for the top distinct candidates."""
    index = {id(c): i for i, c in enumerate(result.candidates)}
    picked = []
    for r, _ in distinct_top(rows, len(rows)):
        i = index[id(r["candidate"])]
        if i not in picked:
            picked.append(i)
        if len(picked) == n_plots:
            break
    pngs = []
    with open(f"{out_prefix}.metaplot.tsv", "w") as h:
        h.write("rank\tcandidate\torientation\tmatch_length\tn_sites\toffset\tmean_signal\n")
        for rank, i in enumerate(picked, start=1):
            label = result.candidates[i].label
            for orient, lines in metaplot_profiles(result, i).items():
                for cls, n_sites, mean in lines:
                    for off, m in zip(PROFILE_OFFSETS, mean):
                        h.write(f"{rank}\t{label}\t{orient}\t{cls}\t{n_sites}\t{off}\t{_fmt(m)}\n")
            pngs.append(write_metaplot_png(result, i, f"{out_prefix}.metaplot.{rank}.png"))
    return pngs


def write_reports(result, out_prefix, min_sites=1000, max_len=None, n_metaplots=3, rule=CallRule()):
    """Write ``PREFIX.kmers.tsv`` / ``PREFIX.candidates.tsv`` / ``PREFIX.sums.npz``; return the report text.

    With ``result.cand_profile``, also metaplots of the top ``n_metaplots``
    distinct candidates (:func:`write_metaplots`). ``rule``: the call's
    thresholds (:func:`check_candidate`).
    """
    k, offsets = result.k, result.offsets
    max_len = max_len or result.cand_signal.shape[2] - 1
    ratio, z = kmer_table(result, min_sites)
    ratio_c, z_c = kmer_table(result, min_sites, capped=True)
    d_art = int(np.flatnonzero(offsets == -1)[0])
    best = []
    with open(f"{out_prefix}.kmers.tsv", "w") as h:
        h.write("kmer\tn_sites\tratio_art\tz_art\tbest_offset\tratio_best\tz_best\texcess_art"
                "\tratio_art_capped\tz_art_capped\n")
        order = np.argsort(-np.nan_to_num(z[:, d_art], nan=-np.inf), kind="stable")
        for code in order:
            zz = np.where(np.isfinite(z[code]), z[code], -np.inf)
            j = int(np.argmax(zz)) if np.isfinite(zz).any() else d_art
            row = (kmer_str(code, k), int(result.kmer_sites[code]), ratio[code, d_art], z[code, d_art],
                   int(offsets[j]), ratio[code, j], z[code, j],
                   result.kmer_signal[code, d_art] - result.kmer_background[code],
                   ratio_c[code, d_art], z_c[code, d_art])
            h.write("\t".join(_fmt(v) for v in row) + "\n")
            if np.isfinite(z[code, j]):
                best.append((z[code, j], kmer_str(code, k), int(offsets[j]), ratio[code, j]))
    rows = candidate_table(result, min_sites)
    for r in rows:
        r["check"] = check_candidate(r, rule)
    lengths = range(3, max_len + 1)
    robust_keys = ("kmer_ratio_capped", "kmer_z_capped", "capped_ge5", "capped_ge8", "rise", "ci_lo", "ci_hi")
    with open(f"{out_prefix}.candidates.tsv", "w") as h:
        # New columns go after the old ones, so the old ones keep their places.
        h.write("candidate\torientation\tkmer\tkmer_ratio\tkmer_z\tratio_ge5\tratio_ge8\t"
                + "\t".join(f"ratio_L{n}" for n in lengths) + "\t"
                + "\t".join(f"sites_L{n}" for n in lengths) + "\tnames\t"
                + "kmer_ratio_capped\tkmer_z_capped\tcapped_ge5\tcapped_ge8\trise\tci_lo_ge8\tci_hi_ge8\t"
                + "\t".join(f"capped_L{n}" for n in lengths) + "\tcall_check\n")
        for r in rows:
            h.write("\t".join(
                [r["candidate"].label, r["orientation"], r["kmer"]]
                + [_fmt(r[key]) for key in ("kmer_ratio", "kmer_z", "ratio_ge5", "ratio_ge8")]
                + [_fmt(r["ratio_by_length"][n]) for n in lengths]
                + [str(r["sites_by_length"][n]) for n in lengths]
                + ["; ".join(r["candidate"].names)]
                + [_fmt(r[key]) for key in robust_keys]
                + [_fmt(r["capped_by_length"][n]) for n in lengths]
                + ["; ".join(r["check"]) or "pass"]
            ) + "\n")
    np.savez_compressed(
        f"{out_prefix}.sums.npz", k=k, offsets=offsets,
        kmer_signal=result.kmer_signal, kmer_background=result.kmer_background, kmer_sites=result.kmer_sites,
        cand_signal=result.cand_signal, cand_background=result.cand_background, cand_sites=result.cand_sites,
        candidates=np.array([c.label for c in result.candidates]),
        cap=result.cap, kmer_signal_capped=result.kmer_signal_capped,
        kmer_background_capped=result.kmer_background_capped, cand_signal_capped=result.cand_signal_capped,
        cand_background_capped=result.cand_background_capped, cand_boot_signal=result.cand_boot_signal,
        cand_boot_background=result.cand_boot_background,
        **({} if result.cand_profile is None else
           dict(cand_profile=result.cand_profile, profile_offsets=PROFILE_OFFSETS)),
    )

    lines = [f"Scanned {len(result.chroms)} chromosomes, {len(result.candidates)} candidate sequences."]
    if np.isfinite(result.cap):
        lines.append(f"Per-site cap (artifact base and background mean): {result.cap:.4g}.")
    call = call_adapter(rows, rule)
    if call is None:
        lines.append("No candidate looks like an artifact source (see the tables below).")
        raw_only = [r for r in rows if r["kmer_z"] >= rule.min_z and not check_candidate(r, rule, robust=False)]
        if raw_only:
            r = raw_only[0]
            lines.append(f"{r['candidate'].label} ({r['orientation']} strand) passes the raw rule but not the "
                         f"robust checks: " + "; ".join(r["check"]) + ".")
    else:
        names = call["candidate"].names
        lines.append(
            f"Likely artifact source: {call['candidate'].label} ({call['orientation']} strand), "
            f"{names[0]}" + (f" and {len(names) - 1} more" if len(names) > 1 else "")
            + f". 5' k-mer {call['kmer']} at {call['kmer_ratio']:.1f}x (z = {call['kmer_z']:.1f}); "
            f"{call['ratio_ge5']:.1f}x at sites matching >= 5 bases"
            + (f", {call['ratio_ge8']:.1f}x at >= 8" if np.isfinite(call["ratio_ge8"]) else "")
            + (f"; capped {call['capped_ge8']:.1f}x at >= {DEEP_LEN}" if np.isfinite(call["capped_ge8"]) else "")
            + (f" (95% CI {call['ci_lo']:.1f}-{call['ci_hi']:.1f})" if np.isfinite(call["ci_lo"]) else "")
            + (f", rise {call['rise']:.1f}" if np.isfinite(call["rise"]) else "") + "."
        )
    lines.append("")
    lines.append("Top k-mers by z at any offset (offset = signal position - k-mer start; -1 = artifact base):")
    lines.append(f"  {'kmer':<8}{'offset':>6}{'ratio':>10}{'z':>8}")
    for zz, km, off, rr in sorted(best, reverse=True)[:10]:
        lines.append(f"  {km:<8}{off:>6}{rr:>10.2f}{zz:>8.1f}")
    lines.append("")
    lines.append("Top candidates (5' k-mer at the artifact base; ratio at sites matching >= 5 / >= 8 bases;")
    lines.append(f"capped ratio at >= {DEEP_LEN} and rise = capped >= {DEEP_LEN} / capped 3 bases; candidates with "
                 "the same scores,")
    lines.append("which differ only past where any site matches, are merged; why each is or isn't called below it,")
    lines.append("raw rule first, then the robust checks; all reasons are in call_check):")
    for r, similar in distinct_top(rows, 8):
        names = r["candidate"].names
        more = len(names) - 1 + similar
        lines.append(
            f"  {r['candidate'].label:<22}{r['orientation']:<10}{r['kmer_ratio']:>8.2f} z={r['kmer_z']:>5.1f}"
            f"  >=5:{r['ratio_ge5']:>8.1f}  >=8:{r['ratio_ge8']:>8.1f}  cap:{r['capped_ge8']:>8.1f}"
            f"  rise:{r['rise']:>6.1f}  {names[0]}"
            + (f" (+{more} more)" if more else "")
        )
        # Robust reasons only once the raw rule passes (all are in call_check).
        why = check_candidate(r, rule, robust=False) or r["check"]
        lines.append("      " + ("called" if r is call else "passes" if not why else "not called: " + "; ".join(why)))
    if result.cand_profile is not None and n_metaplots:
        pngs = write_metaplots(result, rows, out_prefix, n_metaplots)
        lines.append("")
        lines.append(f"Metaplots of the top {len(pngs)} candidates: " + ", ".join(pngs)
                     + f" (values in {out_prefix}.metaplot.tsv).")
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Scan strand-specific bigWig signal for k-mer spike artifacts and rank known "
            "adapters/primers as their likely source, for data whose adapter isn't known."
        ),
        epilog=textwrap.dedent(
            """\
            Example:
              kackle-scan -i plus.bw -I minus.bw -f genome.fa -c chrom.sizes -o sample

            Writes PREFIX.kmers.tsv (every k-mer's enrichment at the artifact base and at its
            best offset), PREFIX.candidates.tsv (candidates ranked, with ratio by matching
            length, raw and with per-site capping, and why each is or isn't called),
            PREFIX.sums.npz (raw and capped sums), PREFIX.metaplot.<rank>.png and
            PREFIX.metaplot.tsv (signal around the top candidates' sites, by match length)
            and prints a report. A causal adapter's spike keeps rising with matching length;
            a chance k-mer hit doesn't. A candidate is called if it passes the raw rule (5'
            k-mer z >= 6, >= 5x at >= 5 matching bases, no fall from >= 5 to >= 8) and, at
            >= 8 matching bases with per-site capping, the robust checks: capped ratio,
            its bootstrap lower bound, and its rise over 3 matching bases (hot loci and
            sequence context fail these). If one is found,
            correct with: kackle ... -f genome.fa --adapter SEQ (FASTA mode).
            """
        ),
        formatter_class=KackleArgumentFormatter,
    )
    parser.add_argument("-i", "--in_pl_bw", metavar="BIGWIG", required=True, help="Plus-strand bigWig.")
    parser.add_argument("-I", "--in_mn_bw", metavar="BIGWIG", required=True,
                        help="Minus-strand bigWig (absolute values are used).")
    parser.add_argument("-f", "--fasta", metavar="FASTA", required=True, help="Reference FASTA (indexed with pyfaidx).")
    parser.add_argument("-c", "--chrom_sizes", metavar="FILE", required=True,
                        help="Chromosome sizes; chromosomes missing from the FASTA or either bigWig are skipped.")
    parser.add_argument("-o", "--out-prefix", metavar="PREFIX", required=True, help="Output prefix.")
    parser.add_argument("-a", "--candidates", metavar="TSV", action="append", default=[],
                        help="Extra candidate file (sequence<TAB>name per line; repeatable).")
    parser.add_argument("--candidate", metavar="SEQ[=NAME]", action="append", default=[],
                        help="Extra candidate sequence (repeatable). Leading Ns mark a junction UMI.")
    parser.add_argument("--no-default-candidates", action="store_true",
                        help="Don't use the bundled lists (fastp's known adapters, nascent-RNA 3' adapters).")
    parser.add_argument("-k", "--kmer", type=int, default=5, help="k-mer length of the adapter-agnostic table.")
    parser.add_argument("-D", "--max-offset", type=int, default=8, help="Offsets -D..D around each k-mer.")
    parser.add_argument("--max-len", type=int, default=16, help="Candidate prefix length profiled.")
    parser.add_argument("--min-sites", type=int, default=1000, help="k-mers with fewer sites get no z.")
    parser.add_argument("--metaplots", type=int, default=3, metavar="N",
                        help="Metaplots of signal around the top N distinct candidates' sites, by match "
                             "length (0 = none, which skips their extra pass over the signal).")
    parser.add_argument("--cap-quantile", type=float, default=CAP_QUANTILE, metavar="Q",
                        help="Cap each site's artifact-base value and background mean at this quantile of the "
                             "nonzero per-base signal and background means (one extra pass over the bigWigs), "
                             "for the capped columns and robust checks; 0 = no cap (capped = raw).")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_REPS, metavar="N",
                        help=f"Bootstrap replicates over sites matching >= {DEEP_LEN} bases, for the capped "
                             "ratio's 95%% interval (0 = none, skipping the interval check).")
    parser.add_argument("--bootstrap-seed", type=int, default=0, help="Seed of the bootstrap weights.")
    parser.add_argument("--min-capped-ratio", type=float, default=CALL_MIN_CAPPED, metavar="X",
                        help=f"Call only if the capped ratio at >= {DEEP_LEN} matching bases reaches this "
                             "(0 = no check).")
    parser.add_argument("--min-ci-lower", type=float, default=CALL_MIN_CI_LOWER, metavar="X",
                        help="... and its bootstrap 95%% lower bound reaches this (0 = no check).")
    parser.add_argument("--min-rise", type=float, default=CALL_MIN_RISE, metavar="X",
                        help=f"... and capped ratio at >= {DEEP_LEN} / capped ratio at 3 matching bases "
                             "reaches this (0 = no check).")
    parser.add_argument("--chroms", metavar="LIST", help="Comma-separated chromosome subset (default: all but chrM).")
    parser.add_argument("--genome-cache", metavar="DIR",
                        help="Optional: cache the genome 2-bit packed here (~0.75 GB for hg38; any candidates).")
    parser.add_argument("--read-piece", type=int, default=1 << 24,
                        help="bigWig bases read at a time (0 = whole chromosome).")
    parser.add_argument("--read-jobs", type=int, default=2, help="figwig read threads per strand.")
    parser.add_argument("--numba-threads", default="auto",
                        help="Numba threads, or 'auto' (NUMBA_NUM_THREADS, else the CPU affinity).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Per-chromosome progress and stage timings.")
    args = parser.parse_args(argv)
    if args.numba_threads != "auto":
        args.numba_threads = int(args.numba_threads)
    if not 0 <= args.cap_quantile < 1:
        parser.error("--cap-quantile must be in [0, 1)")
    if args.bootstrap < 0:
        parser.error("--bootstrap must be >= 0")
    return args


def run_scan(argv=None):
    """Entry point for the ``kackle-scan`` console script."""
    args = parse_args(argv)
    from numba import set_num_threads

    from kackle.correction import thread_budget

    set_num_threads(thread_budget() if args.numba_threads == "auto" else args.numba_threads)
    candidates = read_candidates(args.candidates, args.candidate, args.max_len,
                                 defaults=not args.no_default_candidates)
    fasta = open_fasta(args.fasta)
    wanted = set(args.chroms.split(",")) if args.chroms else None
    chroms = intersect_ordered(
        read_chrom_sizes(args.chrom_sizes), fasta.keys(),
        bigwig_chrom_sizes(args.in_pl_bw), bigwig_chrom_sizes(args.in_mn_bw), key=lambda item: item[0],
    )
    chroms = [c for c in chroms if (c[0] in wanted if wanted else c[0] != "chrM")]
    if not chroms:
        sys.exit("kackle-scan: no chromosomes in common between the chrom sizes, FASTA and bigWigs")
    result = scan_bigwigs(
        args.in_pl_bw, args.in_mn_bw, args.fasta, chroms, candidates,
        k=args.kmer, max_offset=args.max_offset, max_len=args.max_len,
        genome_cache_dir=args.genome_cache, read_piece=args.read_piece, read_jobs=args.read_jobs,
        verbose=args.verbose, profile=args.metaplots > 0,
        cap_quantile=args.cap_quantile, bootstrap=args.bootstrap, seed=args.bootstrap_seed,
    )
    if args.verbose:
        print("Time by stage: " + ", ".join(
            f"{key}: {v:.1f}s" if isinstance(v, float) else f"{key}: {v}" for key, v in result.timings.items()
        ), file=sys.stderr)
    rule = CallRule(min_capped=args.min_capped_ratio, min_ci_lower=args.min_ci_lower, min_rise=args.min_rise)
    sys.stdout.write(write_reports(result, args.out_prefix, args.min_sites, args.max_len, args.metaplots, rule))


if __name__ == "__main__":
    run_scan()
