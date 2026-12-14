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
    scan_nonzero,
    scan_profile,
    scan_site_codes,
    scan_site_counts,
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
#: Heuristic call: the top candidate's k-mer z, and its ratio over sites
#: matching at least 5 bases, must reach these, and the ratio must not fall
#: from 5 to 8 matching bases.
CALL_MIN_Z = 6.0
CALL_MIN_RATIO = 5.0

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
    return SiteTree(
        child=np.array(child, np.int32).reshape(-1, 4),
        start3=start3,
        parent=np.array(parent, np.int64),
        node_kmer=node_kmer,
        paths=[walk(c.prefix, False) for c in candidates],
        skips=np.array(skips, np.int64),
        skip_index=[skips.index(c.skip) for c in candidates],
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
):
    """Scan a strand pair over ``chroms`` (``[(chrom, size)]``); returns a :class:`ScanResult`.

    ``profile`` also sums the signal at every offset in ``PROFILE_OFFSETS``
    around each candidate site, for metaplots (one more pass over the nonzero
    bases per strand pair).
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
            del tracks, sites
            if verbose:
                print(f"{chrom} done ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    strand_pool.shutdown()

    # Subtree totals give "matches at least L" (the node of the first L bases);
    # exact-length sums are differences along each candidate's path.
    up_art, up_bg, up_n = up_the_tree(dart, tree.parent), up_the_tree(dbg, tree.parent), up_the_tree(dn, tree.parent)
    shape = (2, len(candidates), max_len + 1)
    cart, cbg, cn = np.zeros(shape), np.zeros(shape), np.zeros(shape, np.int64)
    up_prof = up_the_tree(dprof, tree.parent) if profile else None
    cprof = np.zeros(shape + (PROFILE_OFFSETS.size,)) if profile else None
    for i, path in enumerate(tree.paths):
        si = tree.skip_index[i]
        for li, node in enumerate(path):
            nxt_node = path[li + 1] if li + 1 < len(path) else None
            for o in range(2):
                cart[o, i, li + 3] = up_art[o, si, node] - (up_art[o, si, nxt_node] if nxt_node is not None else 0)
                cbg[o, i, li + 3] = up_bg[o, si, node] - (up_bg[o, si, nxt_node] if nxt_node is not None else 0)
                cn[o, i, li + 3] = up_n[node] - (up_n[nxt_node] if nxt_node is not None else 0)
                if profile:
                    cprof[o, i, li + 3] = up_prof[o, si, :, node] - (
                        up_prof[o, si, :, nxt_node] if nxt_node is not None else 0)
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


def kmer_table(result, min_sites=1000):
    """``(ratio, z)``, each ``(4^k, n_offsets)``; z only for k-mers with ``min_sites`` sites."""
    ratio = _ratio(result.kmer_signal, result.kmer_background[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log2(np.where(ratio > 0, ratio, np.nan))
    ok = (result.kmer_sites >= min_sites)[:, None] & np.isfinite(lr)
    return ratio, robust_z(lr, ok)


def candidate_table(result, min_sites=1000):
    """One dict per candidate and orientation, ranked by the 5' k-mer's z."""
    k, offsets = result.k, result.offsets
    ratio, z = kmer_table(result, min_sites)
    col = {int(d): j for j, d in enumerate(offsets)}
    rows = []
    for i, cand in enumerate(result.candidates):
        for o, orient in enumerate(("same", "opposite")):
            # Opposite orientation at offset -1 - skip is the same orientation's
            # reverse-complement k-mer at offset k + skip.
            kr = kz = np.nan
            if len(cand.prefix) >= k:
                if o == 0 and -1 - cand.skip in col:
                    code, j = kmer_code(cand.prefix[:k]), col[-1 - cand.skip]
                    kr, kz = ratio[code, j], z[code, j]
                elif o == 1 and k + cand.skip in col:
                    code, j = kmer_code(revcomp(cand.prefix[:k])), col[k + cand.skip]
                    kr, kz = ratio[code, j], z[code, j]
            art, bg = result.cand_signal[o, i], result.cand_background[o, i]
            at_least = _ratio(np.cumsum(art[::-1])[::-1], np.cumsum(bg[::-1])[::-1])
            n = len(cand.prefix)
            rows.append(dict(
                candidate=cand, orientation=orient, kmer=cand.prefix[:k], kmer_ratio=kr, kmer_z=kz,
                ratio_ge5=at_least[5] if n >= 5 else np.nan,
                ratio_ge8=at_least[8] if n >= 8 else np.nan,
                ratio_by_length=_ratio(art, bg), sites_by_length=result.cand_sites[o, i],
            ))
    rows.sort(key=lambda r: -np.nan_to_num(r["kmer_z"], nan=-np.inf))
    return rows


def call_adapter(rows):
    """The top candidate row if it looks causal (heuristic; see ``CALL_MIN_*``), else None."""
    if not rows:
        return None
    top = rows[0]
    ge5, ge8 = top["ratio_ge5"], top["ratio_ge8"]
    if not (top["kmer_z"] >= CALL_MIN_Z and ge5 >= CALL_MIN_RATIO):
        return None
    if np.isfinite(ge8) and ge8 < ge5:
        return None
    return top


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


def write_reports(result, out_prefix, min_sites=1000, max_len=None, n_metaplots=3):
    """Write ``PREFIX.kmers.tsv`` / ``PREFIX.candidates.tsv`` / ``PREFIX.sums.npz``; return the report text.

    With ``result.cand_profile``, also metaplots of the top ``n_metaplots``
    distinct candidates (:func:`write_metaplots`).
    """
    k, offsets = result.k, result.offsets
    max_len = max_len or result.cand_signal.shape[2] - 1
    ratio, z = kmer_table(result, min_sites)
    d_art = int(np.flatnonzero(offsets == -1)[0])
    best = []
    with open(f"{out_prefix}.kmers.tsv", "w") as h:
        h.write("kmer\tn_sites\tratio_art\tz_art\tbest_offset\tratio_best\tz_best\texcess_art\n")
        order = np.argsort(-np.nan_to_num(z[:, d_art], nan=-np.inf), kind="stable")
        for code in order:
            zz = np.where(np.isfinite(z[code]), z[code], -np.inf)
            j = int(np.argmax(zz)) if np.isfinite(zz).any() else d_art
            row = (kmer_str(code, k), int(result.kmer_sites[code]), ratio[code, d_art], z[code, d_art],
                   int(offsets[j]), ratio[code, j], z[code, j],
                   result.kmer_signal[code, d_art] - result.kmer_background[code])
            h.write("\t".join(_fmt(v) for v in row) + "\n")
            if np.isfinite(z[code, j]):
                best.append((z[code, j], kmer_str(code, k), int(offsets[j]), ratio[code, j]))
    rows = candidate_table(result, min_sites)
    lengths = range(3, max_len + 1)
    with open(f"{out_prefix}.candidates.tsv", "w") as h:
        h.write("candidate\torientation\tkmer\tkmer_ratio\tkmer_z\tratio_ge5\tratio_ge8\t"
                + "\t".join(f"ratio_L{n}" for n in lengths) + "\t"
                + "\t".join(f"sites_L{n}" for n in lengths) + "\tnames\n")
        for r in rows:
            h.write("\t".join(
                [r["candidate"].label, r["orientation"], r["kmer"]]
                + [_fmt(r[key]) for key in ("kmer_ratio", "kmer_z", "ratio_ge5", "ratio_ge8")]
                + [_fmt(r["ratio_by_length"][n]) for n in lengths]
                + [str(r["sites_by_length"][n]) for n in lengths]
                + ["; ".join(r["candidate"].names)]
            ) + "\n")
    np.savez_compressed(
        f"{out_prefix}.sums.npz", k=k, offsets=offsets,
        kmer_signal=result.kmer_signal, kmer_background=result.kmer_background, kmer_sites=result.kmer_sites,
        cand_signal=result.cand_signal, cand_background=result.cand_background, cand_sites=result.cand_sites,
        candidates=np.array([c.label for c in result.candidates]),
        **({} if result.cand_profile is None else
           dict(cand_profile=result.cand_profile, profile_offsets=PROFILE_OFFSETS)),
    )

    lines = [f"Scanned {len(result.chroms)} chromosomes, {len(result.candidates)} candidate sequences."]
    call = call_adapter(rows)
    if call is None:
        lines.append("No candidate looks like an artifact source (see the tables below).")
    else:
        names = call["candidate"].names
        lines.append(
            f"Likely artifact source: {call['candidate'].label} ({call['orientation']} strand), "
            f"{names[0]}" + (f" and {len(names) - 1} more" if len(names) > 1 else "")
            + f". 5' k-mer {call['kmer']} at {call['kmer_ratio']:.1f}x (z = {call['kmer_z']:.1f}); "
            f"{call['ratio_ge5']:.1f}x at sites matching >= 5 bases"
            + (f", {call['ratio_ge8']:.1f}x at >= 8." if np.isfinite(call["ratio_ge8"]) else ".")
        )
    lines.append("")
    lines.append("Top k-mers by z at any offset (offset = signal position - k-mer start; -1 = artifact base):")
    lines.append(f"  {'kmer':<8}{'offset':>6}{'ratio':>10}{'z':>8}")
    for zz, km, off, rr in sorted(best, reverse=True)[:10]:
        lines.append(f"  {km:<8}{off:>6}{rr:>10.2f}{zz:>8.1f}")
    lines.append("")
    lines.append("Top candidates (5' k-mer at the artifact base; ratio at sites matching >= 5 / >= 8 bases;")
    lines.append("candidates with the same scores, which differ only past where any site matches, are merged):")
    for r, similar in distinct_top(rows, 8):
        names = r["candidate"].names
        more = len(names) - 1 + similar
        lines.append(
            f"  {r['candidate'].label:<22}{r['orientation']:<10}{r['kmer_ratio']:>8.2f} z={r['kmer_z']:>5.1f}"
            f"  >=5:{r['ratio_ge5']:>8.1f}  >=8:{r['ratio_ge8']:>8.1f}  {names[0]}"
            + (f" (+{more} more)" if more else "")
        )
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
            length), PREFIX.sums.npz (raw sums), PREFIX.metaplot.<rank>.png and
            PREFIX.metaplot.tsv (signal around the top candidates' sites, by match length)
            and prints a report. A causal adapter's spike keeps rising with matching length;
            a chance k-mer hit doesn't. If one is found,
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
    )
    if args.verbose:
        print("Time by stage: " + ", ".join(
            f"{key}: {v:.1f}s" if isinstance(v, float) else f"{key}: {v}" for key, v in result.timings.items()
        ), file=sys.stderr)
    sys.stdout.write(write_reports(result, args.out_prefix, args.min_sites, args.max_len, args.metaplots))


if __name__ == "__main__":
    run_scan()
