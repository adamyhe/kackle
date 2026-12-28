"""Adapter look-alike sites and the single-pass screen."""

import numpy as np
import pandas as pd
import pytest

import kackle.correction as cli
from kackle.adapter import (
    AdapterSiteProvider,
    IUPAC,
    adapter_masks,
    calibrate_adapter,
    calibrate_tiers_from_enrichment,
    format_tiers,
    parse_min_match,
    parse_tiers,
)
from kackle.bigwig import read_chrom_values, write_bigwig
from kackle.computation import correct_adapter_sites

ADAPTER = "TGGAATTCTCGG"
COMP = str.maketrans("ACGTacgtN", "TGCAtgcaN")


def leading_ns(adapter):
    return len(adapter) - len(adapter.lstrip("N"))


def reference_length(window, adapter, min_match):
    """Pure-Python (match length, mismatches in it), (0, 0) if not a candidate.

    Leading adapter ``N``s are not compared and lengths count from after them.
    """
    mm, last, last_mm, cand = 0, 0, 0, False
    skip = leading_ns(adapter)
    for k, a in enumerate(adapter):
        if k < skip:
            continue
        b = window[k].upper() if k < len(window) else "N"
        if b in "ACGT" and b in IUPAC[a]:
            last, last_mm = k + 1 - skip, mm
            if last >= min_match[mm]:
                cand = True
        else:
            mm += 1
            if mm > len(min_match) - 1:
                break
    return (last, last_mm) if cand else (0, 0)


def reference_prefixes(window, adapter):
    """[(length, mismatches)] for every adapter prefix that ends on a match."""
    out, mm = [], 0
    skip = leading_ns(adapter)
    for k, a in enumerate(adapter):
        if k < skip:
            continue
        b = window[k].upper() if k < len(window) else "N"
        if b in "ACGT" and b in IUPAC[a]:
            out.append((k + 1 - skip, mm))
        else:
            mm += 1
    return out


def reference_tier(window, adapter, min_match, tiers):
    """Index (1-based) of the qualifying tier with the lowest fold, 0 if none.

    A tier qualifies when some prefix of at least its length has at most its
    mismatches (any number up to the candidate limit when unset).
    """
    top = len(min_match) - 1
    prefixes = reference_prefixes(window, adapter)
    best, tier = float("inf"), 0
    for i, (min_len, max_mm, fold, *_) in enumerate(tiers, start=1):
        limit = top if max_mm is None else min(max_mm, top)
        if any(l >= min_len and m <= limit for l, m in prefixes) and fold < best:
            best, tier = fold, i
    return tier


def reference_sites(seq, adapter, min_match, tiers):
    """{strand: [(start, tier)]} by brute force over every full window."""
    k = len(adapter)
    out = {"+": [], "-": []}
    for p in range(len(seq) - k + 1):
        for strand, window in (("+", seq[p : p + k]), ("-", seq[p : p + k].translate(COMP)[::-1])):
            length, _ = reference_length(window, adapter, min_match)
            if length:
                out[strand].append((p, reference_tier(window, adapter, min_match, tiers)))
    return out


def adapter_rich_genome(tmp_path, size=6000, seed=0, name="chr1"):
    rng = np.random.default_rng(seed)
    seq = list(rng.choice(list("ACGT"), size))
    for pos in rng.integers(0, size - 12, size // 40):
        piece = list(ADAPTER[: rng.integers(3, 13)])
        if rng.random() < 0.5:
            piece[rng.integers(0, len(piece))] = rng.choice(list("ACGT"))
        if rng.random() < 0.5:
            piece = list("".join(piece).translate(COMP)[::-1])
        seq[pos : pos + len(piece)] = piece
    seq = "".join(seq)
    seq = seq[:1000] + "NNNNN" + seq[1005:2000].lower() + seq[2000:]
    fasta = tmp_path / "genome.fa"
    fasta.write_text(f">{name}\n{seq}\n")
    return fasta, seq


@pytest.mark.parametrize(
    "adapter,min_match",
    [(ADAPTER, (3, 5)), (ADAPTER, (4,)), ("TGGNATTC", (3, 4, 7)), ("NNNNNN" + ADAPTER, (3, 5)), ("NNTGGNATTC", (3, 4, 7))],
)
def test_provider_matches_brute_force(tmp_path, adapter, min_match):
    fasta, seq = adapter_rich_genome(tmp_path)
    # Overlapping tiers: exact matches of 4+ beat the any-mismatch 6+ tier,
    # which beats the 5/1 tier; with three budgets, 5/1 needs the middle one.
    tiers = ((4, 0, 4.0), (5, 1, 5.5), (6, None, 5.0), (8, None, 3.0))
    provider = AdapterSiteProvider(fasta, adapter, min_match=min_match, tiers=tiers)
    want = reference_sites(seq, adapter, min_match, tiers)
    got = provider.starts_for_chrom("chr1")
    assert len(got) == len(tiers) + 1
    if len(min_match) > 1:  # with no mismatches allowed, 4/0 takes every 6-7 match
        assert all(len(d["+"]) for d in got)
    for strand in "+-":
        expected = sorted(want[strand])
        found = sorted((int(p), t) for t, d in enumerate(got) for p in d[strand])
        assert found == expected
        assert len(expected) > 50
        for d in got:
            assert np.all(np.diff(d[strand]) > 0)
    rng = np.random.default_rng(1)
    for lo, hi in [(0, 10), (995, 1010), (5990, 7000)] + [tuple(sorted(rng.integers(-5, 6005, 2))) for _ in range(20)]:
        region = provider.starts_for_region("chr1", lo, hi)
        for d_all, d_reg in zip(got, region):
            for strand in "+-":
                w = d_all[strand]
                assert d_reg[strand].tolist() == w[(w >= lo) & (w < hi)].tolist()


def test_exact_tier_ignores_a_longer_match_with_a_mismatch(tmp_path):
    # TGGA, then a mismatch, then the rest of the adapter: the longest match
    # (12 bases, 1 mismatch) must not hide the exact 4-base prefix.
    from kackle.adapter import adapter_masks, sequence_masks
    from kackle.computation import adapter_match_lengths

    window = "TGGACTTCTCGG"
    lengths = adapter_match_lengths(
        sequence_masks(window), adapter_masks(ADAPTER), np.array([3, 5], dtype=np.int64)
    )
    assert lengths[0].tolist() == [4, 12]
    fasta = tmp_path / "g.fa"
    fasta.write_text(">chr1\n" + "C" * 30 + window + "C" * 30 + "\n")
    p = AdapterSiteProvider(fasta, tiers=((4, 0, 7.0), (12, 1, 2.0), (13, None, 1.0)))
    assert [d["+"].tolist() for d in p.starts_for_chrom("chr1")] == [[], [], [30], []]
    p = AdapterSiteProvider(fasta, tiers=((4, 0, 7.0), (5, None, 9.0)))
    assert [d["+"].tolist() for d in p.starts_for_chrom("chr1")] == [[], [30], []]


def test_leading_ns_are_skipped(tmp_path):
    # A UMI adapter finds the same look-alikes as its fixed part, with the
    # window (and so the artifact base) extended over the Ns, which lie 5' of
    # the look-alike in RNA sense: plus starts move back by the UMI length;
    # on minus the Ns extend the window rightward, so starts stay put.
    fasta, seq = adapter_rich_genome(tmp_path, size=20_000)
    umi = AdapterSiteProvider(fasta, "NNNNNN" + ADAPTER)
    plain = AdapterSiteProvider(fasta, ADAPTER)
    assert umi.skip == 6 and plain.skip == 0
    got, want = umi.starts_for_chrom("chr1"), plain.starts_for_chrom("chr1")
    n = len(seq)
    for g, w in zip(got, want):
        assert len(w["+"]) and len(w["-"])
        # Only windows that still fit in the chromosome with the UMI added.
        assert g["+"].tolist() == [s - 6 for s in w["+"].tolist() if s >= 6]
        assert g["-"].tolist() == [s for s in w["-"].tolist() if s + 18 <= n]
    # Without the skip every position would be a candidate (N matches anything).
    assert sum(len(d["+"]) for d in got) < n // 10


@pytest.mark.parametrize(
    "adapter,min_match,skip",
    [(ADAPTER, (3, 5), 0), (ADAPTER, (4,), 0), ("TGGNATTC", (3, 4, 7), 0),
     ("NNNNNN" + ADAPTER, (3, 5), 6), ("TGG", (1, 2, 3), 0), ("NNTGGAA", (5, 5), 2)],
)
def test_adapter_candidates_match_reference_kernel(adapter, min_match, skip):
    from kackle.adapter import _COMPLEMENT, sequence_masks
    from kackle.computation import adapter_candidates, adapter_match_lengths

    rng = np.random.default_rng(len(adapter) + skip)
    masks = adapter_masks(adapter)
    mm = np.array(min_match, dtype=np.int64)
    # Adapter-rich random sequence crossing several 65,536-window chunks.
    seq = list(rng.choice(list("ACGTacgtN"), 200_000, p=[0.24] * 4 + [0.009] * 4 + [0.004]))
    for pos in rng.integers(0, len(seq) - 20, 8_000):
        piece = list(ADAPTER[: rng.integers(3, 13)])
        if rng.random() < 0.5:
            piece[rng.integers(0, len(piece))] = rng.choice(list("ACGT"))
        if rng.random() < 0.5:
            piece = list("".join(piece).translate(COMP)[::-1])
        seq[pos : pos + len(piece)] = piece
    seq = sequence_masks("".join(seq))
    n_full = None
    for sub in (seq, seq[:0], seq[: len(adapter) - 1], seq[: len(adapter)], seq[:1000]):
        ref = adapter_match_lengths(sub, masks, mm, skip)
        want = np.flatnonzero(ref[:, -1])
        n_full = len(want) if n_full is None else n_full
        starts, lengths = adapter_candidates(sub, masks, mm, skip, False)
        assert starts.tolist() == want.tolist()
        assert np.array_equal(lengths, ref[want])
        # Minus strand: in place with complemented masks == the reversed
        # reverse complement, mapped back to genomic window starts.
        rc_ref = adapter_match_lengths(_COMPLEMENT[sub[::-1]], masks, mm, skip)
        q = np.flatnonzero(rc_ref[:, -1])[::-1]
        starts, lengths = adapter_candidates(sub, _COMPLEMENT[masks], mm, skip, True)
        assert starts.tolist() == (rc_ref.shape[0] - 1 - q).tolist()
        assert np.array_equal(lengths, rc_ref[q])
    assert n_full > 1_000


def test_leading_ns_count_toward_window_not_length():
    from kackle.adapter import adapter_masks, sequence_masks
    from kackle.computation import adapter_match_lengths

    window = sequence_masks("ACGTTGGACTTC")
    mm = np.array([3, 5], dtype=np.int64)
    assert adapter_match_lengths(window, adapter_masks("NNNNTGGAATTC"), mm, 4)[0].tolist() == [4, 8]
    # Without the skip the Ns count: an 8-base exact match.
    assert adapter_match_lengths(window, adapter_masks("NNNNTGGAATTC"), mm)[0].tolist() == [8, 12]


@pytest.mark.parametrize("adapter,min_match", [("NNNN", (1,)), ("NNNNTGG", (4,))])
def test_leading_ns_validation(tmp_path, adapter, min_match):
    fasta, _ = adapter_rich_genome(tmp_path)
    with pytest.raises(ValueError):
        AdapterSiteProvider(fasta, adapter, min_match=min_match)


def resolved_sites(provider, chrom, run_min_reads):
    """{(strand, start): (fold, min_reads)} as the pipeline applies them."""
    out = {}
    tiers = provider.starts_for_chrom(chrom)
    for d, fold, m in zip(tiers, provider.pass_thresholds, provider.pass_min_reads):
        for strand, starts in d.items():
            for p in starts.tolist():
                out[(strand, p)] = (fold, run_min_reads if m is None else m)
    return out


def test_default_tiers_need_two_reads_only_at_no_tier_sites(tmp_path):
    from kackle.adapter import DEFAULT_TIERS

    fasta, _ = adapter_rich_genome(tmp_path, size=20_000)
    p = AdapterSiteProvider(fasta)
    assert p.tiers == DEFAULT_TIERS
    assert p.pass_thresholds == (10.0, 10.0, 7.0, 5.0, 3.0)
    assert p.pass_min_reads == (2, None, None, None, None)
    # The exact-3 tier follows the threshold; the lowest fold still wins.
    assert AdapterSiteProvider(fasta, threshold=6).pass_thresholds == (6.0, 6.0, 7.0, 5.0, 3.0)
    # Same sites, folds and minimums as the validated explicit configuration
    # (--min-reads 2 --adapter-tiers 3/0:10:1,4/0:7:1,8:5:1,10:3:1).
    explicit = AdapterSiteProvider(
        fasta, tiers=parse_tiers("3/0:10:1,4/0:7:1,8:5:1,10:3:1"), base_min_reads=None
    )
    got = resolved_sites(p, "chr1", 1)
    assert got == resolved_sites(explicit, "chr1", 2)
    # Bare TGG keeps a minimum of 1; only no-tier sites need 2.
    by_tier = p.starts_for_chrom("chr1")
    assert len(by_tier[0]["+"]) > 10 and len(by_tier[1]["+"]) > 10
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError):
            AdapterSiteProvider(fasta, base_min_reads=bad)


def test_parsers_and_validation(tmp_path):
    assert parse_min_match("3,5") == (3, 5)
    assert parse_tiers("10:3,8:5") == ((8, None, 5.0, None), (10, None, 3.0, None))
    assert parse_tiers("8:5,4/0:7,4:9") == (
        (4, 0, 7.0, None), (4, None, 9.0, None), (8, None, 5.0, None)
    )
    assert parse_tiers("3/0:10:1,8:5:2") == ((3, 0, 10.0, 1), (8, None, 5.0, 2))
    assert parse_tiers("") == ()
    assert parse_tiers("3/0,8") == ((3, 0, None, None), (8, None, None, None))
    assert parse_tiers("3/0::1") == ((3, 0, None, 1),)
    for bad in ("8:5,8:3", "4/0:7,4/0:5", "4/x:7", "0:5", "4/-1:5", "4:0",
                "4:7:0", "4:7:x", "4:7:1:1", "4:7:1.5", "4/0:7:1,4/0:5:2"):
        with pytest.raises(ValueError):
            parse_tiers(bad)
    for bad in ("", "5,3", "0"):
        with pytest.raises(ValueError):
            parse_min_match(bad)
    with pytest.raises(ValueError):
        adapter_masks("TGGX")
    fasta, _ = adapter_rich_genome(tmp_path)
    p = AdapterSiteProvider(fasta, tiers=((8, 5), (10, 3)), threshold=10)
    assert p.pass_thresholds == (10.0, 5.0, 3.0)
    assert p.pass_min_reads == (2, None, None)
    p = AdapterSiteProvider(fasta, tiers=((8, None, 5, 2), (10, 3)), threshold=10, base_min_reads=None)
    assert p.pass_min_reads == (None, 2, None)
    assert p.max_motif_length == 12


@pytest.mark.parametrize("strand", ["+", "-"])
def test_single_pass_screen_rescreens_without_flagged_sites(strand):
    off = 1 if strand == "+" else 0
    signal = np.ones(200, dtype=np.int32)
    starts = np.array([60, 63, 66, 120], dtype=np.int32)
    art = starts - off
    # 100 fails the plain screen next to 500 (mean ~27) but passes once the
    # 500 is left out; 9 is a candidate that is never flagged.
    signal[art] = [500, 100, 9, 4]
    thr = np.full(4, 10.0)
    draws = np.array([correct_adapter_sites(signal, starts, thr, 10, strand, None, k) for k in range(2000)])
    changed = np.flatnonzero((draws != signal).any(0))
    assert set(changed) == set(art[:2])
    # Only the 500 is flagged in stage 1, so the 100's stage-2 background
    # leaves it out but keeps the unflagged 9: (9 + 17 ones) / 18. The 500's
    # background still holds the 100 (as after a TGG pass): (100 + 9 + 17) / 19.
    assert abs(draws[:, art[1]].mean() - 26 / 18) < 0.1
    assert abs(draws[:, art[0]].mean() - 126 / 19) < 0.3
    # Per-site thresholds: the lone 4 passes at 3x but not at 10x.
    thr[3] = 3.0
    flagged = np.array([correct_adapter_sites(signal, starts, thr, 10, strand, None, k)[art[3]] for k in range(200)])
    assert flagged.mean() < 2


def spiky_inputs(tmp_path, provider, chrom_sizes, value=50):
    """Spikes of ``value`` on an empty background at sites with no other site within 2 * source."""
    paths = {}
    for strand, sign in (("+", 1.0), ("-", -1.0)):
        rows = []
        for chrom, size in chrom_sizes:
            anchors = np.sort(np.concatenate([
                d[strand] + (12 if strand == "-" else 0) for d in provider.starts_for_chrom(chrom)
            ]))
            gaps = np.diff(anchors)
            lone = anchors[1:-1][(gaps[:-1] > 20) & (gaps[1:] > 20)]
            vals = np.zeros(size)
            vals[lone - 1 if strand == "+" else lone] = value
            far = np.ones(size, bool)
            for a in anchors:
                far[max(a - 25, 0) : a + 25] = False
            vals[np.flatnonzero(far)[::5]] = 1
            pos = np.flatnonzero(vals)
            rows.append(pd.DataFrame({"chrom": chrom, "start": pos, "end": pos + 1, "value": sign * vals[pos]}))
        paths[strand] = tmp_path / f"in{strand}.bw"
        write_bigwig(pd.concat(rows, ignore_index=True), paths[strand], chrom_sizes)
    return paths


@pytest.mark.parametrize("backend,workers", [("thread", 1), ("thread", 3), ("process", 2)])
def test_adapter_mode_chunked_matches_whole(tmp_path, backend, workers):
    fasta, seq = adapter_rich_genome(tmp_path, size=20_000)
    chrom_sizes = [("chr1", len(seq))]
    provider = AdapterSiteProvider(fasta)
    inputs = spiky_inputs(tmp_path, provider, chrom_sizes)
    outs = {}
    for label, chunk_size in (("whole", 0), ("chunked", 1_500)):
        outs[label] = {s: tmp_path / f"{label}{s}.bw" for s in "+-"}
        cli.correct_bigwigs(
            inputs, outs[label], chrom_sizes, motif_site_provider=provider,
            chrom_workers=workers, worker_backend=backend, chunk_size=chunk_size,
            verbose=False, resample="base",
        )
    for s in "+-":
        assert outs["chunked"][s].read_bytes() == outs["whole"][s].read_bytes()
        got = read_chrom_values(outs["whole"][s], "chr1")
        inp = np.abs(read_chrom_values(inputs[s], "chr1"))
        assert (inp == 50).sum() > 20
        assert np.array_equal(got, np.where(inp == 50, 0, inp))


def test_adapter_tier_min_reads(tmp_path):
    # Single reads at lone sites: --min-reads 2 keeps them, except in the tier
    # that sets its own minimum of 1 (exact matches of 4+).
    fasta, seq = adapter_rich_genome(tmp_path, size=20_000)
    chrom_sizes = [("chr1", len(seq))]
    provider = AdapterSiteProvider(fasta, tiers=((4, 0, 7.0, 1), (8, None, 5.0)))
    inputs = spiky_inputs(tmp_path, provider, chrom_sizes, value=1)
    out = {s: tmp_path / f"out{s}.bw" for s in "+-"}
    cli.correct_bigwigs(inputs, out, chrom_sizes, motif_site_provider=provider,
                        chunk_size=1_500, verbose=False, min_reads=2)
    tiers = provider.starts_for_chrom("chr1")
    for s in "+-":
        art = [t[s] + 12 if s == "-" else t[s] - 1 for t in tiers]
        got = read_chrom_values(out[s], "chr1")
        inp = np.abs(read_chrom_values(inputs[s], "chr1"))
        hit = [a[inp[a] == 1] for a in art]
        assert all(h.size > 3 for h in hit)
        assert np.all(got[hit[1]] == 0)  # own minimum of 1
        assert np.all(got[hit[0]] == 1) and np.all(got[hit[2]] == 1)  # --min-reads 2
        keep = np.ones(inp.size, bool)
        keep[hit[1]] = False
        assert np.array_equal(got[keep], inp[keep])


def test_cli_rejects_bad_adapter_combinations(monkeypatch, tmp_path):
    base = ["kackle", "-i", "a", "-I", "b", "-o", "c", "-O", "d", "-c", "e"]
    for extra in (["--adapter", ADAPTER], ["-f", "g", "--adapter", ADAPTER, "-k", "TGG"],
                  ["-f", "g", "--adapter", ADAPTER, "--resample", "window"]):
        monkeypatch.setattr("sys.argv", base + extra)
        with pytest.raises(SystemExit):
            cli.parse_args()
    monkeypatch.setattr("sys.argv", base + ["-f", "g", "--adapter", ADAPTER])
    args = cli.parse_args()
    assert args.resample == "base"
    assert args.adapter_tiers == "auto"
    assert args.adapter_base_min_reads == 2 and args.min_reads == 1
    monkeypatch.setattr("sys.argv", base + ["-f", "g", "--adapter", ADAPTER, "--adapter-tiers", "3/0,4/0:7,8:5,10:3"])
    assert parse_tiers(cli.parse_args().adapter_tiers) == parse_tiers("3/0,4/0:7,8:5,10:3")
    monkeypatch.setattr("sys.argv", base + ["-f", "g"])
    assert cli.parse_args().resample == "base"
    monkeypatch.setattr("sys.argv", base + ["-f", "g", "--resample", "window"])
    assert cli.parse_args().resample == "window"


def test_calibrate_tiers_from_enrichment_maps_classes_and_skips_clean():
    # Completely clean track -> no tiers, base_threshold = inf (all skipped)
    clean_e = np.array([0.8, 1.0, 1.1, 0.9, 1.2, 1.0, 1.1, 0.9, 1.0, 1.0])
    tiers, base_thr = calibrate_tiers_from_enrichment(clean_e)
    assert tiers == ()
    assert not np.isfinite(base_thr)

    # Severe track with clean 3/0 and 5-7/1, enriched 4/0..10+/0 and 8+/1
    severe_e = np.array([1.1, 5.0, 20.0, 60.0, 150.0, 400.0, 900.0, 1.2, 70.0, 200.0])
    tiers, base_thr = calibrate_tiers_from_enrichment(severe_e)
    assert not np.isfinite(base_thr)
    assert format_tiers(tiers) == "4/0:10:2,5/0:7:2,6/0:5:2,7/0:4.5:2,8/0:3:1,8/1:4:1,10/1:3:1"
    # Respects default_min_reads floor when user passes --min-reads 2
    tiers_mr2, _ = calibrate_tiers_from_enrichment(severe_e, default_min_reads=2)
    assert all(t[3] >= 2 for t in tiers_mr2)

    # Mild/sparse track where L>=8 sits at 10-30x still gets min_reads=1 at 8+
    mild_e = np.array([1.0, 1.2, 2.0, 4.0, 8.0, 15.0, 25.0, 0.9, 6.0, 12.0])
    mild_tiers, _ = calibrate_tiers_from_enrichment(mild_e)
    assert format_tiers(mild_tiers) == "5/0:15:3,6/0:10:2,8/0:6:1,8/1:10:2,10/1:6:1"


def test_calibrate_adapter_leaves_clean_track_untouched(tmp_path):
    """A clean sparse track gets no active tiers and is returned unchanged."""
    fasta, seq = adapter_rich_genome(tmp_path, size=40_000, seed=10)
    chrom_sizes = [("chr1", len(seq))]
    rng = np.random.default_rng(11)
    inputs = {}
    for s, sign in (("+", 1.0), ("-", -1.0)):
        vals = rng.poisson(0.08, size=len(seq))
        pos = np.flatnonzero(vals)
        inputs[s] = tmp_path / f"clean{s}.bw"
        write_bigwig(pd.DataFrame({"chrom": "chr1", "start": pos, "end": pos + 1, "value": sign * vals[pos]}),
                     inputs[s], chrom_sizes)

    base = AdapterSiteProvider(fasta, ADAPTER)
    calib_provider, res = calibrate_adapter(base, inputs, chrom_sizes)
    assert res.tiers == ()
    assert not np.isfinite(calib_provider.threshold)
    assert "track clean" in res.format_report()
    out = {s: tmp_path / f"out{s}.bw" for s in "+-"}
    cli.correct_bigwigs(inputs, out, chrom_sizes, motif_site_provider=calib_provider, chunk_size=5_000, verbose=False)
    for s in "+-":
        assert np.array_equal(read_chrom_values(out[s], "chr1"), np.abs(read_chrom_values(inputs[s], "chr1")))


def test_calibrate_adapter_skips_clean_short_matches_and_corrects_long_spikes(tmp_path):
    """Spikes only at >= 6-bp matches: 3/0 & 4/0 are skipped (real peaks spared), >= 6-bp spikes removed."""
    fasta, seq = adapter_rich_genome(tmp_path, size=80_000, seed=21)
    chrom_sizes = [("chr1", len(seq))]
    base = AdapterSiteProvider(fasta, ADAPTER)
    rng = np.random.default_rng(22)

    inputs = {}
    planted_long = {}
    planted_short_real = {}
    for s, sign in (("+", 1.0), ("-", -1.0)):
        found = base._candidates("chr1", 0, len(seq), (s,))
        starts, lengths = found[s]
        art = starts - 1 if s == "+" else starts + len(ADAPTER)
        ok = (art >= 20) & (art < len(seq) - 20)
        art, lengths = art[ok], lengths[ok]
        vals = rng.poisson(0.2, size=len(seq)).astype(np.int32)
        # Plant strong spikes ONLY at exact >= 6-bp matches
        long_art = art[lengths[:, 0] >= 6]
        assert long_art.size >= 30
        vals[long_art] = 40
        planted_long[s] = long_art
        # Plant a few genuine biological peaks (25 reads) at bare 3/0 sites (not enriched overall)
        bare3 = art[(lengths[:, 0] == 3) & (lengths[:, 1] < 5)]
        short_peaks = bare3[:: max(1, bare3.size // 5)][:5]
        vals[short_peaks] = 25
        planted_short_real[s] = short_peaks
        pos = np.flatnonzero(vals)
        inputs[s] = tmp_path / f"mix{s}.bw"
        write_bigwig(pd.DataFrame({"chrom": "chr1", "start": pos, "end": pos + 1, "value": sign * vals[pos]}),
                     inputs[s], chrom_sizes)

    calib_provider, res = calibrate_adapter(base, inputs, chrom_sizes)
    # 3/0 and 4/0 should NOT be in calibrated tiers; >= 6-bp matches should be active
    assert not any(t[0] <= 4 and t[1] == 0 for t in res.tiers)
    assert any(t[0] >= 6 for t in res.tiers)

    outs = {}
    for label, cs in (("whole", 0), ("chunked", 10_000)):
        outs[label] = {s: tmp_path / f"{label}{s}.bw" for s in "+-"}
        cli.correct_bigwigs(inputs, outs[label], chrom_sizes, motif_site_provider=calib_provider,
                            chunk_size=cs, verbose=False, seed=42)
    for s in "+-":
        assert outs["chunked"][s].read_bytes() == outs["whole"][s].read_bytes()
        got = np.abs(read_chrom_values(outs["whole"][s], "chr1"))
        # Genuine peaks at unenriched 3/0 sites are completely preserved
        assert np.all(got[planted_short_real[s]] == 25)
        # Enriched >= 6-bp spikes are crushed
        assert got[planted_long[s]].mean() < 2.0


def test_calibrate_adapter_chunked_matches_whole_and_cached(tmp_path):
    """Chunked streaming calibration matches whole-chrom calibration bit-for-bit, with or without site cache."""
    fasta, seq = adapter_rich_genome(tmp_path, size=40_000, seed=31)
    chrom_sizes = [("chr1", len(seq))]
    base_uncached = AdapterSiteProvider(fasta, ADAPTER)
    rng = np.random.default_rng(32)

    inputs = {}
    for s, sign in (("+", 1.0), ("-", -1.0)):
        found = base_uncached._candidates("chr1", 0, len(seq), (s,))
        starts, lengths = found[s]
        art = starts - 1 if s == "+" else starts + len(ADAPTER)
        ok = (art >= 20) & (art < len(seq) - 20)
        art, lengths = art[ok], lengths[ok]
        vals = rng.poisson(0.15, size=len(seq)).astype(np.int32)
        # Plant spikes on BOTH strands, with stronger signal on minus strand to verify minus-strand cache lookup.
        vals[art[lengths[:, 0] >= 6]] = 50 if s == "-" else 20
        pos = np.flatnonzero(vals)
        inputs[s] = tmp_path / f"chk{s}.bw"
        write_bigwig(pd.DataFrame({"chrom": "chr1", "start": pos, "end": pos + 1, "value": sign * vals[pos]}),
                     inputs[s], chrom_sizes)

    cache_dir = tmp_path / "site_cache"
    base_cached = AdapterSiteProvider(fasta, ADAPTER, site_cache_dir=str(cache_dir))

    _, ref = calibrate_adapter(base_uncached, inputs, chrom_sizes, chunk_size=0)
    for label, prov, cs in (
        ("chunked_uncached", base_uncached, 7_500),
        ("whole_cached", base_cached, 0),
        ("chunked_cached", base_cached, 7_500),
    ):
        _, res = calibrate_adapter(prov, inputs, chrom_sizes, chunk_size=cs)
        assert np.array_equal(res.sites, ref.sites), label
        assert np.allclose(res.enrichment_raw, ref.enrichment_raw, equal_nan=True, rtol=1e-12, atol=1e-12), label
        assert np.allclose(res.enrichment_capped, ref.enrichment_capped, equal_nan=True, rtol=1e-12, atol=1e-12), label
        assert res.tiers == ref.tiers, label
        assert res.base_threshold == ref.base_threshold, label
