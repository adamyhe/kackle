"""``kackle-scan``: adapter look-alike enrichment, checked against a brute-force reference."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from kackle import scan
from kackle.bigwig import write_bigwig
from kackle.computation import n_runs, pack_codes, revcomp_codes, unpack_codes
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


def brute_force(fasta, chrom_sizes, dense, candidates, k, offsets, max_len):
    """Every sum straight from its definition, one site at a time."""
    n_kmer = 4 ** k
    kart = np.zeros((n_kmer, offsets.size)); kbg = np.zeros(n_kmer); kn = np.zeros(n_kmer, np.int64)
    shape = (2, len(candidates), max_len + 1)
    cart, cbg, cn = np.zeros(shape), np.zeros(shape), np.zeros(shape, np.int64)
    cprof = np.zeros(shape + (scan.PROFILE_OFFSETS.size,))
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

                for p in range(lo, hi):
                    if o == 0 and (codes[p:p + k] < 4).all():
                        code = int(sum(int(c) << (2 * (k - 1 - j)) for j, c in enumerate(codes[p:p + k])))
                        kn[code] += 1
                        kbg[code] += bg(p - 1)
                        kart[code] += sig[p + offsets]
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
    return kart, kbg, kn, cart, cbg, cn, cprof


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
    expected = brute_force(fasta, CHROMS, dense, candidates, k, offsets, max_len)
    runs = {}
    for label, cache_dir in (("live", None), ("cold", tmp_path / "gc"), ("warm", tmp_path / "gc")):
        runs[label] = scan.scan_bigwigs(
            str(paths["+"]), str(paths["-"]), str(fasta), CHROMS, candidates, k=k,
            max_offset=max_offset, max_len=max_len, genome_cache_dir=cache_dir, read_piece=read_piece,
            profile=label != "live",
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
            vals = rng.poisson(1.0, n).astype(np.float64)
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
