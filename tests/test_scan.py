"""``kackle-scan``: adapter look-alike enrichment, checked against a brute-force reference."""

import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from kackle import scan
from kackle.bigwig import write_bigwig
from kackle.computation import keyed_uniform, n_runs, pack_codes, revcomp_codes, unpack_codes
from kackle.motifs import _sequence_codes, open_fasta
from kackle.site_cache import GenomeCache

from test_chunking import random_genome

CHROMS = [("chr1", 4_000), ("chr2", 2_500), ("chrT", 60)]


def test_pack_unpack_and_revcomp_round_trip():
    rng = np.random.default_rng(0)
    for size in [0, 1, 3, 4, 5, 17, 1000]:
        codes = rng.integers(0, 5, size).astype(np.uint8)
        codes[rng.random(size) < 0.3] = 4
        edges = np.diff(np.concatenate([[0], (codes == 4).astype(np.int8), [0]]))
        expected = np.stack([np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)], 1).reshape(-1, 2)
        assert np.array_equal(n_runs(codes), expected)
        out = np.empty(size, np.uint8)
        unpack_codes(pack_codes(codes), n_runs(codes), out)
        assert np.array_equal(out, codes)
        rc = np.empty(size, np.uint8)
        revcomp_codes(codes, rc)
        assert np.array_equal(rc, np.array([3, 2, 1, 0, 4], np.uint8)[codes[::-1]])


def test_read_candidates_skips_reverse_complements_and_merges(tmp_path):
    tsv = tmp_path / "c.tsv"
    tsv.write_text("# comment\nTGGAATTCTCGG\tra3 | >ra3 | >alias\nNNNNNNtggaattctcgg\tumi\n\nTGGAATTCTCGGNACGT\tdup\n")
    cands = scan.read_candidates([tsv], ["ccgaga=rc_like"], max_len=8, defaults=False)
    got = {(c.skip, c.prefix): c.names for c in cands}
    assert got[(0, "TGGAATTC")] == ("ra3 | alias [fwd]", "dup [fwd]")
    assert got[(6, "TGGAATTC")] == ("umi [fwd]",)  # no reverse complement for UMI candidates
    assert got[(0, "CCGAGAAT")] == ("ra3 | alias [rc]", "dup [rc]")
    assert got[(0, "CCGAGA")] == ("rc_like [fwd]",)
    assert got[(0, "TCTCGG")] == ("rc_like [rc]",)
    assert len(scan.read_candidates(max_len=16)) > 50  # bundled lists load
    with pytest.raises(ValueError):
        scan.read_candidates(extra=["NNAC"], defaults=False)


def write_tracks(tmp_path, chrom_sizes, seed=0, density=0.05):
    """Sparse random signal on both strands (minus negative), and the dense absolute values."""
    rng = np.random.default_rng(seed)
    paths, dense = {}, {}
    for strand, sign in (("+", 1.0), ("-", -1.0)):
        rows = []
        for chrom, size in chrom_sizes:
            vals = np.where(rng.random(size) < density, rng.integers(1, 50, size), 0).astype(np.float64)
            dense[strand, chrom] = vals
            pos = np.flatnonzero(vals)
            rows.append(pd.DataFrame({"chrom": chrom, "start": pos, "end": pos + 1, "value": sign * vals[pos]}))
        paths[strand] = tmp_path / f"track{strand}.bw"
        write_bigwig(pd.concat(rows, ignore_index=True), paths[strand], chrom_sizes)
    return paths, dense


def poisson1(u):
    """Poisson(1) by inversion, as the bootstrap kernel draws it."""
    cdf = np.cumsum([math.exp(-1.0) / math.factorial(i) for i in range(13)])
    w = 0
    while w < 12 and u > cdf[w]:
        w += 1
    return w


def brute_force(fasta, chrom_sizes, dense, candidates, k, offsets, max_len, cap=np.inf, n_reps=0, seed=0):
    """Every sum straight from its definition, one site at a time.

    Also capped sums (each site's values capped at ``cap``) and ``n_reps``
    bootstrap replicates of the capped sums over sites matching >= DEEP_LEN
    bases, returned in a dict after the raw sums.
    """
    n_kmer = 4 ** k
    kart = np.zeros((n_kmer, offsets.size)); kbg = np.zeros(n_kmer); kn = np.zeros(n_kmer, np.int64)
    shape = (2, len(candidates), max_len + 1)
    cart, cbg, cn = np.zeros(shape), np.zeros(shape), np.zeros(shape, np.int64)
    cprof = np.zeros(shape + (scan.PROFILE_OFFSETS.size,))
    capped = dict(kmer_signal_capped=np.zeros_like(kart), kmer_background_capped=np.zeros_like(kbg),
                  cand_signal_capped=np.zeros_like(cart), cand_background_capped=np.zeros_like(cbg))
    boot_art = np.zeros((n_reps, 2, len(candidates)))
    boot_bg = np.zeros_like(boot_art)
    cand_codes = [[ "ACGT".index(b) for b in c.prefix] for c in candidates]
    max_skip = max([c.skip for c in candidates] + [0])
    fa = open_fasta(fasta)
    for chrom, n in chrom_sizes:
        fwd = _sequence_codes(str(fa[chrom][:]))
        lo = scan.MARGIN + max(0, -int(offsets.min()), max_skip)
        hi = n - scan.MARGIN - max(k, max_len, int(offsets.max()) + 1)
        for s in "+-":
            codes = fwd if s == "+" else np.array([3, 2, 1, 0, 4], np.uint8)[fwd[::-1]]
            for tr in "+-":
                o = 0 if s == tr else 1
                sig = dense[tr, chrom] if s == "+" else dense[tr, chrom][::-1]

                def bg(a):
                    return (sig[a + scan.FLANK_IN:a + scan.FLANK_OUT + 1].sum()
                            + sig[a - scan.FLANK_OUT:a - scan.FLANK_IN + 1].sum()) / scan.BG_OFFSETS.size

                key = scan.boot_key(seed, chrom, s)
                for p in range(lo, hi):
                    if o == 0 and (codes[p:p + k] < 4).all():
                        code = int(sum(int(c) << (2 * (k - 1 - j)) for j, c in enumerate(codes[p:p + k])))
                        kn[code] += 1
                        kbg[code] += bg(p - 1)
                        kart[code] += sig[p + offsets]
                        capped["kmer_background_capped"][code] += min(bg(p - 1), cap)
                        capped["kmer_signal_capped"][code] += np.minimum(sig[p + offsets], cap)
                    weights = [poisson1(keyed_uniform(key, p, r)) for r in range(n_reps)]
                    for i, cand in enumerate(candidates):
                        length = 0
                        while length < len(cand_codes[i]) and codes[p + length] == cand_codes[i][length]:
                            length += 1
                        if length >= 3:
                            a = p - 1 - cand.skip
                            cart[o, i, length] += sig[a]
                            cbg[o, i, length] += bg(a)
                            cn[o, i, length] += 1
                            cprof[o, i, length] += sig[a + scan.PROFILE_OFFSETS]
                            capped["cand_signal_capped"][o, i, length] += min(sig[a], cap)
                            capped["cand_background_capped"][o, i, length] += min(bg(a), cap)
                            if length >= scan.DEEP_LEN:
                                for r, w in enumerate(weights):
                                    boot_art[r, o, i] += w * min(sig[a], cap)
                                    boot_bg[r, o, i] += w * min(bg(a), cap)
    for i, cand in enumerate(candidates):
        if len(cand.prefix) < scan.DEEP_LEN:
            boot_art[:, :, i] = boot_bg[:, :, i] = np.nan
    extra = dict(capped, cand_boot_signal=boot_art, cand_boot_background=boot_bg)
    return kart, kbg, kn, cart, cbg, cn, cprof, extra


@pytest.mark.parametrize("read_piece", [0, 700])
def test_scan_matches_brute_force_and_genome_cache(tmp_path, read_piece):
    fasta = random_genome(tmp_path, CHROMS)
    paths, dense = write_tracks(tmp_path, CHROMS)
    candidates = scan.read_candidates(
        extra=["TGGAATTC=ra3", "NNNTGGAT=umi", "GGTT=short", "ACGTACGTAC=other", "TGGCC=x"],
        max_len=9, defaults=False,
    )
    k, max_offset, max_len = 4, 3, 9
    offsets = np.arange(-max_offset, max_offset + 1)
    expected = brute_force(fasta, CHROMS, dense, candidates, k, offsets, max_len)[:-1]
    runs = {}
    for label, cache_dir in (("live", None), ("cold", tmp_path / "gc"), ("warm", tmp_path / "gc")):
        runs[label] = scan.scan_bigwigs(
            str(paths["+"]), str(paths["-"]), str(fasta), CHROMS, candidates, k=k,
            max_offset=max_offset, max_len=max_len, genome_cache_dir=cache_dir, read_piece=read_piece,
            profile=label != "live", cap_quantile=0, bootstrap=0,
        )
    assert runs["cold"].timings["genome cache hits"] == 0
    assert runs["warm"].timings["genome cache hits"] == len(CHROMS)
    names = ("kmer_signal", "kmer_background", "kmer_sites", "cand_signal", "cand_background", "cand_sites",
             "cand_profile")
    assert runs["live"].cand_profile is None
    for label, got in runs.items():
        for name, want in zip(names, expected):
            if got.cand_profile is None and name == "cand_profile":
                continue
            np.testing.assert_allclose(getattr(got, name), want, rtol=1e-9, atol=1e-9, err_msg=f"{label} {name}")
    assert expected[5].sum() > 1000 and expected[0].sum() > 0  # the test exercises real sites


def test_genome_cache_round_trips_and_is_shared_by_copies(tmp_path):
    fasta = random_genome(tmp_path, CHROMS)
    cache = GenomeCache(tmp_path / "gc", fasta)
    fa = open_fasta(fasta)
    for chrom, _ in CHROMS:
        assert cache.load(chrom) is None
        codes = _sequence_codes(str(fa[chrom][:]))
        cache.store(chrom, codes)
        cache.store(chrom, codes)  # a second writer is a no-op
        packed, runs, length = cache.load(chrom)
        out = np.empty(length, np.uint8)
        unpack_codes(packed, runs, out)
        assert np.array_equal(out, codes)
    copy = tmp_path / "copy.fa"
    copy.write_bytes(fasta.read_bytes())
    assert GenomeCache(tmp_path / "gc", copy).path == cache.path
    copy.write_text(fasta.read_text().replace("A", "C", 1))
    assert GenomeCache(tmp_path / "gc", copy).path != cache.path


def test_cli_names_a_planted_adapter(tmp_path, capsys):
    """Spikes before look-alikes of the TruSeq small-RNA 3' adapter, scaled by match length."""
    sizes = [("chr1", 150_000), ("chr2", 100_000)]
    fasta = random_genome(tmp_path, sizes, seed=3)
    adapter = "TGGAATTCTCGG"
    rng = np.random.default_rng(1)
    fa = open_fasta(fasta)
    (tmp_path / "chrom.sizes").write_text("".join(f"{c}\t{n}\n" for c, n in sizes))
    paths = {}
    for strand, sign in (("+", 1.0), ("-", -1.0)):
        rows = []
        for chrom, n in sizes:
            seq = str(fa[chrom][:]).upper()
            if strand == "-":
                seq = scan.revcomp(seq)
            # Variable coverage, as in real tracks; on flat Poisson(1) the per-site
            # cap (~5) would bound every capped ratio near 5.
            vals = rng.poisson(variable_rate(rng, n)).astype(np.float64)
            for p in range(1, n - len(adapter)):
                length = 0
                while length < len(adapter) and seq[p + length] == adapter[length]:
                    length += 1
                if length >= 4:
                    vals[p - 1] += 3.0 * 4 ** (length - 4)
            if strand == "-":
                vals = vals[::-1]
            pos = np.flatnonzero(vals)
            rows.append(pd.DataFrame({"chrom": chrom, "start": pos, "end": pos + 1, "value": sign * vals[pos]}))
        paths[strand] = tmp_path / f"spiky{strand}.bw"
        write_bigwig(pd.concat(rows, ignore_index=True), paths[strand], sizes)
    out = tmp_path / "out"
    scan.run_scan([
        "-i", str(paths["+"]), "-I", str(paths["-"]), "-f", str(fasta), "-c", str(tmp_path / "chrom.sizes"),
        "-o", str(out), "--min-sites", "20", "--numba-threads", "2",
    ])
    report = capsys.readouterr().out
    assert "Likely artifact source: TGGAATTCTCGG" in report
    assert (tmp_path / "out.kmers.tsv").read_text().splitlines()[1].startswith("TGGAA\t")
    top = (tmp_path / "out.candidates.tsv").read_text().splitlines()[1].split("\t")
    assert top[0].startswith("TGGAATTCTCGG") and top[1] == "same"
    # Metaplots: the spike at the artifact base grows with match length.
    assert all((tmp_path / f"out.metaplot.{r}.png").stat().st_size > 0 for r in (1, 2, 3))
    assert not (tmp_path / "out.metaplot.4.png").exists()
    mean = {}
    for line in (tmp_path / "out.metaplot.tsv").read_text().splitlines()[1:]:
        rank, cand, orient, cls, n_sites, off, m = line.split("\t")
        if rank == "1" and orient == "same":
            assert cand.startswith("TGGAATTCTCGG")
            mean[cls, int(off)] = float(m)
    spike = [mean[cls, 0] / mean[cls, 30] for cls in ("3", "4", "5", "6-7", ">=8")]
    assert spike[0] < 2 < spike[1] and spike == sorted(spike) and spike[-1] > 100


def test_cli_reports_nothing_on_clean_signal(tmp_path, capsys):
    sizes = [("chr1", 150_000)]
    fasta = random_genome(tmp_path, sizes, seed=4)
    paths, _ = write_tracks(tmp_path, sizes, seed=5, density=0.3)
    (tmp_path / "chrom.sizes").write_text("chr1\t150000\n")
    scan.run_scan([
        "-i", str(paths["+"]), "-I", str(paths["-"]), "-f", str(fasta), "-c", str(tmp_path / "chrom.sizes"),
        "-o", str(tmp_path / "out"), "--min-sites", "20", "--numba-threads", "2", "--metaplots", "0",
    ])
    assert "No candidate looks like an artifact source" in capsys.readouterr().out
    assert not list(tmp_path.glob("out.metaplot*"))


def test_scan_cli_does_not_import_pandas():
    code = "import sys, kackle.scan; assert 'pandas' not in sys.modules, 'pandas imported'"
    subprocess.run([sys.executable, "-c", code], check=True)


DEEP_CANDS = ["TGGAATTC=ra3", "NNNTGGAT=umi", "GGTT=short", "TGGTGGTGG=deep", "NGGTGGTGTT=deep_umi"]


@pytest.mark.parametrize("cap", [1.0, 20.0])
def test_capped_sums_and_bootstrap_match_brute_force(tmp_path, cap):
    """cap 1 caps most background means, cap 20 most nonzero artifact bases."""
    fasta = random_genome(tmp_path, CHROMS)
    paths, dense = write_tracks(tmp_path, CHROMS)
    candidates = scan.read_candidates(extra=DEEP_CANDS, max_len=10, defaults=False)
    k, max_offset, max_len, n_reps = 4, 3, 10, 7
    offsets = np.arange(-max_offset, max_offset + 1)
    *raw, extra = brute_force(fasta, CHROMS, dense, candidates, k, offsets, max_len, cap=cap, n_reps=n_reps,
                              seed=3)
    got = scan.scan_bigwigs(str(paths["+"]), str(paths["-"]), str(fasta), CHROMS, candidates, k=k,
                            max_offset=max_offset, max_len=max_len, cap=cap, bootstrap=n_reps, seed=3)
    assert got.cap == cap
    names = ("kmer_signal", "kmer_background", "kmer_sites", "cand_signal", "cand_background", "cand_sites")
    for name, want in zip(names, raw):
        np.testing.assert_allclose(getattr(got, name), want, rtol=1e-9, atol=1e-9, err_msg=name)
    for name, want in extra.items():
        np.testing.assert_allclose(getattr(got, name), want, rtol=1e-9, atol=1e-6, err_msg=name)
    # The test exercises capping and bootstrapped sites.
    assert (extra["cand_signal_capped"] < raw[3] - 1e-9).any()
    assert (extra["cand_background_capped"] < raw[4] - 1e-9).any() or cap > 10
    assert np.nansum(extra["cand_boot_signal"]) > 0
    # No cap: capped sums are the raw ones.
    plain = scan.scan_bigwigs(str(paths["+"]), str(paths["-"]), str(fasta), CHROMS, candidates, k=k,
                              max_offset=max_offset, max_len=max_len, cap_quantile=0, bootstrap=0)
    assert np.isnan(plain.cap) and plain.cand_boot_signal.shape[0] == 0
    np.testing.assert_allclose(plain.cand_signal_capped, plain.cand_signal, rtol=1e-12)
    np.testing.assert_allclose(plain.kmer_background_capped, plain.kmer_background, rtol=1e-12)


def test_signal_cap_is_the_pooled_quantile(tmp_path):
    paths, dense = write_tracks(tmp_path, CHROMS, seed=2)
    values = []
    for (strand, chrom), sig in dense.items():
        values.append(sig[sig > 0])
        n = sig.size
        w = scan.FLANK_OUT - scan.FLANK_IN + 1
        means = np.array([(sig[g - scan.FLANK_OUT:g - scan.FLANK_IN + 1].sum()
                           + sig[g + scan.FLANK_IN:g + scan.FLANK_OUT + 1].sum()) / (2 * w)
                          for g in range(scan.FLANK_OUT, n - scan.FLANK_OUT)])
        values.append(means[means > 0])
    values = np.concatenate(values)
    for q in (0.5, 0.9, 0.999):
        got = scan.signal_cap(str(paths["+"]), str(paths["-"]), CHROMS, q)
        want = np.quantile(values, q)
        assert abs(np.log2(got / want)) <= 1.5 / scan.CAP_BINS_PER_OCTAVE, (q, got, want)


def uniform_genome(tmp_path, sizes, seed, plant=()):
    """Uniform random A/C/G/T chromosomes; ``plant`` = ``[(chrom, pos, seq)]`` written over them."""
    rng = np.random.default_rng(seed)
    seqs = {chrom: rng.choice(list("ACGT"), n) for chrom, n in sizes}
    for chrom, pos, seq in plant:
        seqs[chrom][pos:pos + len(seq)] = list(seq)
    seqs = {chrom: "".join(s) for chrom, s in seqs.items()}
    fasta = tmp_path / "genome.fa"
    fasta.write_text("".join(f">{chrom}\n{seq}\n" for chrom, seq in seqs.items()))
    (tmp_path / "chrom.sizes").write_text("".join(f"{c}\t{n}\n" for c, n in sizes))
    return fasta, seqs


def match_lengths(seq, target):
    """Exact match length of ``target`` at every start of ``seq``."""
    codes = np.frombuffer(seq.encode(), np.uint8)
    length = np.zeros(codes.size, np.int64)
    alive = np.ones(codes.size, bool)
    for j, c in enumerate(target.encode()):
        shifted = np.zeros(codes.size, np.uint8)
        shifted[:codes.size - j] = codes[j:]
        alive &= shifted == c
        length += alive
    return length


def variable_rate(rng, n, segment=2000):
    """Per-base expected signal, lognormal by 2-kb segment: like real tracks, a few hot regions."""
    return np.repeat(rng.lognormal(-1.0, 1.5, n // segment + 1), segment)[:n]


def write_signal(tmp_path, sizes, seqs, artifact_values, seed, variable=True):
    """Poisson tracks (rate: :func:`variable_rate`, or 1 everywhere), with
    ``artifact_values(chrom, strand, seq, rng, rate)`` -> new values (oriented, NaN = keep)."""
    rng = np.random.default_rng(seed)
    paths = {}
    for strand, sign in (("+", 1.0), ("-", -1.0)):
        rows = []
        for chrom, n in sizes:
            seq = seqs[chrom] if strand == "+" else scan.revcomp(seqs[chrom])
            rate = variable_rate(rng, n) if variable else np.ones(n)
            vals = rng.poisson(rate).astype(np.float64)
            new = artifact_values(chrom, strand, seq, rng, rate)
            ok = np.isfinite(new)
            vals[np.flatnonzero(ok)] = new[ok]
            if strand == "-":
                vals = vals[::-1]
            pos = np.flatnonzero(vals)
            rows.append(pd.DataFrame({"chrom": chrom, "start": pos, "end": pos + 1, "value": sign * vals[pos]}))
        paths[strand] = tmp_path / f"sig{strand}.bw"
        write_bigwig(pd.concat(rows, ignore_index=True), paths[strand], sizes)
    return paths


def run_cli(tmp_path, paths, fasta, extra):
    scan.run_scan([
        "-i", str(paths["+"]), "-I", str(paths["-"]), "-f", str(fasta), "-c", str(tmp_path / "chrom.sizes"),
        "-o", str(tmp_path / "out"), "--min-sites", "20", "--numba-threads", "2", "--metaplots", "0",
        "--no-default-candidates", *extra,
    ])
    with open(tmp_path / "out.candidates.tsv") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        rows = [dict(zip(header, line.rstrip("\n").split("\t"))) for line in fh]
    return rows


SIZES = [("chr1", 400_000), ("chr2", 300_000)]


def test_hot_locus_is_not_called(tmp_path, capsys):
    """One very high artifact base at a full-length match: huge pooled ratios, nothing after capping."""
    cand = "GTCAGTCCTAGCAATG"
    fasta, seqs = uniform_genome(tmp_path, SIZES, seed=11, plant=[("chr1", 200_000, cand)])

    def values(chrom, strand, seq, rng, rate):
        out = np.full(len(seq), np.nan)
        if chrom == "chr1" and strand == "+":
            out[200_000 - 1] = 1e5
        return out

    paths = write_signal(tmp_path, SIZES, seqs, values, seed=12, variable=False)
    rows = run_cli(tmp_path, paths, fasta, ["--candidate", f"{cand}=hot"])
    report = capsys.readouterr().out
    top = rows[0]
    assert top["candidate"] == cand and top["orientation"] == "same"
    # The raw rule passes ...
    assert float(top["kmer_z"]) >= 6 and float(top["ratio_ge5"]) >= 5 and float(top["ratio_ge8"]) > 100
    # ... but capping takes the hot locus down to the background.
    assert float(top["capped_ge8"]) < 3
    assert top["call_check"].startswith("hot locus: capped ratio")
    assert "No candidate looks like an artifact source" in report
    assert "passes the raw rule but not the robust checks: hot locus" in report


def test_flat_enrichment_is_not_called(tmp_path, capsys):
    """Enriched ~7x at 3 matching bases and only a little more at >= 8: context, not mispriming."""
    cand = "ACGGTCATGCATTGCA"
    fasta, seqs = uniform_genome(tmp_path, SIZES, seed=21)

    def values(chrom, strand, seq, rng, rate):
        length = match_lengths(seq, cand)
        out = np.full(len(seq), np.nan)
        for lo, hi, fold in ((3, 7, 8.0), (8, 99, 10.0)):
            p = np.flatnonzero((length >= lo) & (length <= hi))
            p = p[p >= 1]
            out[p - 1] = rng.poisson(fold * rate[p - 1])
        return out

    paths = write_signal(tmp_path, SIZES, seqs, values, seed=22)
    rows = run_cli(tmp_path, paths, fasta, ["--candidate", f"{cand}=flat"])
    report = capsys.readouterr().out
    top = rows[0]
    assert top["candidate"] == cand and top["orientation"] == "same"
    assert float(top["kmer_z"]) >= 6 and float(top["ratio_ge5"]) >= 5
    assert float(top["capped_ge8"]) >= 5  # not a hot locus
    assert float(top["rise"]) < 2
    assert "flat across lengths" in top["call_check"] and "hot locus" not in top["call_check"]
    assert "No candidate looks like an artifact source" in report
    # With the rise check off, it would be called.
    run_cli(tmp_path, paths, fasta, ["--candidate", f"{cand}=flat", "--min-rise", "0", "--min-ci-lower", "0"])
    assert "Likely artifact source: " + cand in capsys.readouterr().out


def test_genome_wide_spike_is_called_with_robust_stats(tmp_path, capsys):
    """Mispriming: ~1x at 3 matching bases, rising steeply with length, at sites all over the genome."""
    cand = "TGGAATTCTCGGGTGC"
    fasta, seqs = uniform_genome(tmp_path, SIZES, seed=31)

    def values(chrom, strand, seq, rng, rate):
        length = match_lengths(seq, cand)
        out = np.full(len(seq), np.nan)
        for lo, hi, fold in ((4, 4, 2.0), (5, 5, 4.0), (6, 7, 8.0), (8, 99, 30.0)):
            p = np.flatnonzero((length >= lo) & (length <= hi))
            p = p[p >= 1]
            out[p - 1] = rng.poisson(fold * rate[p - 1])
        return out

    paths = write_signal(tmp_path, SIZES, seqs, values, seed=32)
    rows = run_cli(tmp_path, paths, fasta, ["--candidate", f"{cand}=ra3", "--candidate", "GCATCGTACCAGTCTA=neg"])
    report = capsys.readouterr().out
    assert "Likely artifact source: " + cand in report
    top = rows[0]
    assert top["candidate"] == cand and top["call_check"] == "pass"
    assert float(top["capped_ge8"]) >= 5 and float(top["ci_lo_ge8"]) >= 3 and float(top["rise"]) >= 3
    neg = next(r for r in rows if r["candidate"] == "GCATCGTACCAGTCTA" and r["orientation"] == "same")
    assert neg["call_check"] != "pass"


def test_homopolymer_prefix_tract_is_not_called(tmp_path, capsys):
    """Poly-T tract enrichment rising with T length must not call FlowCell1 (T10 + AATGAT)."""
    cand = "TTTTTTTTTTAATGAT"
    rng = np.random.default_rng(41)
    # Plant 80 T_10+ tracts: half terminate in A (matching L>=11) and half continue as T_12..15 (exact L=10).
    plant = []
    for k in range(80):
        pos = 1000 + k * 4500
        if k % 2 == 0:
            plant.append(("chr1", pos, "TTTTTTTTTTAATGAT"))
        else:
            plant.append(("chr1", pos, "TTTTTTTTTTTTTTT" + "C"))
    fasta, seqs = uniform_genome(tmp_path, SIZES, seed=41, plant=plant)

    def values(chrom, strand, seq, rng, rate):
        # Signal rises purely with poly-T tract length (independent of bases after T).
        t_len = match_lengths(seq, "T" * 16)
        out = np.full(len(seq), np.nan)
        for lo, hi, fold in ((5, 7, 6.0), (8, 9, 8.0), (10, 10, 10.0), (11, 99, 40.0)):
            p = np.flatnonzero((t_len >= lo) & (t_len <= hi))
            p = p[p >= 1]
            out[p - 1] = rng.poisson(fold * rate[p - 1])
        return out

    paths = write_signal(tmp_path, SIZES, seqs, values, seed=42)
    rows = run_cli(tmp_path, paths, fasta, ["--candidate", f"{cand}=FlowCell1"])
    report = capsys.readouterr().out
    top = next(r for r in rows if r["candidate"] == cand and r["orientation"] == "same")
    assert float(top["kmer_z"]) >= 6 and float(top["ratio_ge5"]) >= 5
    assert float(top["capped_ge8"]) >= 5 and float(top["rise"]) >= 3
    assert "homopolymer prefix" in top["call_check"]
    assert "No candidate looks like an artifact source" in report


def test_homopolymer_prefix_flat_plateau_is_not_called(tmp_path, capsys):
    """Poly-T enrichment that plateaus at 12x regardless of the 11th base is still rejected."""
    cand = "TTTTTTTTTTAATGAT"
    plant = []
    for k in range(80):
        pos = 1000 + k * 4500
        plant.append(("chr1", pos, "TTTTTTTTTTAATGAT" if k % 2 == 0 else "TTTTTTTTTTCGGCTA"))
    fasta, seqs = uniform_genome(tmp_path, SIZES, seed=51, plant=plant)

    def values(chrom, strand, seq, rng, rate):
        t_len = match_lengths(seq, "T" * 10)
        out = np.full(len(seq), np.nan)
        for lo, hi, fold in ((5, 7, 6.0), (8, 9, 8.0), (10, 99, 12.0)):
            p = np.flatnonzero((t_len >= lo) & (t_len <= hi))
            p = p[p >= 1]
            out[p - 1] = rng.poisson(fold * rate[p - 1])
        return out

    paths = write_signal(tmp_path, SIZES, seqs, values, seed=52)
    rows = run_cli(tmp_path, paths, fasta, ["--candidate", f"{cand}=FlowCell1"])
    report = capsys.readouterr().out
    top = next(r for r in rows if r["candidate"] == cand and r["orientation"] == "same")
    assert float(top["capped_ge8"]) >= 5 and float(top["rise"]) >= 3
    assert "does not rise past homopolymer" in top["call_check"]
    assert "No candidate looks like an artifact source" in report


def test_homopolymer_prefix_real_adapter_is_called(tmp_path, capsys):
    """A genuine adapter with a homopolymer prefix still passes when enrichment rises past it."""
    cand = "TTTTTTTTTTAATGAT"
    plant = []
    for k in range(80):
        pos = 1000 + k * 4500
        plant.append(("chr1", pos, "TTTTTTTTTTAATGAT" if k % 2 == 0 else "TTTTTTTTTTCGGCTA"))
    fasta, seqs = uniform_genome(tmp_path, SIZES, seed=61, plant=plant)

    def values(chrom, strand, seq, rng, rate):
        length = match_lengths(seq, cand)
        out = np.full(len(seq), np.nan)
        for lo, hi, fold in ((5, 7, 6.0), (8, 10, 8.0), (11, 99, 40.0)):
            p = np.flatnonzero((length >= lo) & (length <= hi))
            p = p[p >= 1]
            out[p - 1] = rng.poisson(fold * rate[p - 1])
        return out

    paths = write_signal(tmp_path, SIZES, seqs, values, seed=62)
    rows = run_cli(tmp_path, paths, fasta, ["--candidate", f"{cand}=FlowCell1"])
    report = capsys.readouterr().out
    top = next(r for r in rows if r["candidate"] == cand and r["orientation"] == "same")
    assert top["call_check"] == "pass"
    assert "Likely artifact source: " + cand in report
