"""``--site-cache``: located sites stored per genome and reused across runs."""

import os
import shutil

import numpy as np
import pytest

import kackle.correction as cli
from kackle.adapter import AdapterSiteProvider
from kackle.motifs import FastaMotifSiteProvider
from kackle.site_cache import SiteCache, fasta_fingerprint

from test_base_resample import spikes_on_zero
from test_chunking import SPECS, random_genome

CHROMS = [("chr1", 40_000), ("chr2", 3_000), ("chrT", 5)]


def motif(fasta, **kw):
    return FastaMotifSiteProvider(str(fasta), ["TGG:0", "TGGAA:1"], **kw)


def adapter(fasta, **kw):
    return AdapterSiteProvider(str(fasta), "NNTGGAATTCTCGG", min_match=(3, 5, 8), **kw)


def assert_same_sites(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert set(x) == set(y)
        for strand in x:
            assert x[strand].dtype == y[strand].dtype == np.int64
            assert np.array_equal(x[strand], y[strand])


@pytest.mark.parametrize("make", [motif, adapter])
@pytest.mark.parametrize("both_strands", [True, False])
def test_cached_sites_equal_located_sites(tmp_path, make, both_strands):
    fasta = random_genome(tmp_path, CHROMS)
    live = make(fasta, both_strands=both_strands)
    cached = make(fasta, both_strands=both_strands, site_cache_dir=str(tmp_path / "cache"))
    cached.prepare_site_cache([c for c, _ in CHROMS])
    assert all(cached._site_cache.has(c) for c, _ in CHROMS)
    total = 0
    for chrom, start, end in [
        ("chr1", -50, 1_000), ("chr1", 12_345, 30_000), ("chr1", 39_990, 1 << 62),
        ("chr1", 0, 1 << 40), ("chr1", 500, 400), ("chr2", 0, 3_000), ("chrT", 0, 5),
    ]:
        for strands in (None, ("+",), ("-",), ("+", "-")):
            got = cached.starts_for_region(chrom, start, end, strands)
            assert_same_sites(got, live.starts_for_region(chrom, start, end, strands))
            total += sum(arr.size for sites in got for arr in sites.values())
    assert total > 2_000
    for chrom, _ in CHROMS:
        assert_same_sites(cached.starts_for_chrom(chrom), live.starts_for_chrom(chrom))


def test_uncached_chromosomes_are_located(tmp_path):
    fasta = random_genome(tmp_path, CHROMS)
    cached = motif(fasta, site_cache_dir=str(tmp_path / "cache"))
    cached.prepare_site_cache(["chr2"])
    assert not cached._site_cache.has("chr1")
    assert_same_sites(cached.starts_for_chrom("chr1"), motif(fasta).starts_for_chrom("chr1"))


def test_entries_follow_fasta_contents_and_site_settings(tmp_path):
    fasta = random_genome(tmp_path, CHROMS)
    root = str(tmp_path / "cache")
    path = motif(fasta, site_cache_dir=root)._site_cache.path
    # A copy elsewhere (new path, inode and mtime) hits the same entry.
    copy = tmp_path / "copy" / "genome.fa"
    copy.parent.mkdir()
    shutil.copy(fasta, copy)
    assert motif(copy, site_cache_dir=root)._site_cache.path == path
    assert len(os.listdir(os.path.join(root, "fasta"))) == 2  # one hash per copy
    # Same length and layout, one base changed: a different entry.
    text = copy.read_text()
    i = text.index("A", 20_000)
    st_before = copy.stat()
    copy.write_text(text[:i] + "C" + text[i + 1:])
    # Coarse filesystem mtime ticks (~4 ms on Linux) can leave st_mtime_ns unchanged on fast in-place writes.
    os.utime(copy, ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 1_000_000_000))
    os.remove(f"{copy}.fai")
    assert motif(copy, site_cache_dir=root)._site_cache.path != path
    # Motif settings are part of the key.
    other = FastaMotifSiteProvider(str(fasta), ["TGG:0"], site_cache_dir=root)
    assert other._site_cache.path != path
    assert motif(fasta, both_strands=False, site_cache_dir=root)._site_cache.path != path
    # Adapter tiers and thresholds are applied after loading, so they share one entry.
    a = adapter(fasta, site_cache_dir=root)
    b = adapter(fasta, site_cache_dir=root, tiers=((5, 0, 4.0, None),), threshold=3)
    assert a._site_cache.path == b._site_cache.path
    c = AdapterSiteProvider(str(fasta), "NNTGGAATTCTCGG", min_match=(3, 5), site_cache_dir=root)
    assert c._site_cache.path != a._site_cache.path
    # Changed tiers re-split the cached match lengths.
    a.prepare_site_cache(["chr1"])
    live = AdapterSiteProvider(
        str(fasta), "NNTGGAATTCTCGG", min_match=(3, 5, 8), tiers=((5, 0, 4.0, None),), threshold=3
    )
    assert_same_sites(b.starts_for_chrom("chr1"), live.starts_for_chrom("chr1"))


def test_fingerprint_is_the_content_hash(tmp_path):
    fasta = random_genome(tmp_path, CHROMS)
    memo = tmp_path / "memo"
    first = fasta_fingerprint(fasta, memo)
    assert fasta_fingerprint(fasta) == first == fasta_fingerprint(fasta, memo)
    (entry,) = memo.iterdir()
    entry.write_text("memoized")  # the memo is trusted for an unchanged file
    assert fasta_fingerprint(fasta, memo) == "memoized"


def test_partial_and_concurrent_writes(tmp_path):
    fasta = random_genome(tmp_path, CHROMS)
    cache = SiteCache(tmp_path / "cache", fasta, {"kind": "test"})
    tables = [("+", {"starts": np.array([1, 5, 9]), "len": np.array([3, 4, 5], np.int8)})]
    cache.store("chr1", tables)
    # A second writer of the same chromosome (another run) is a no-op.
    cache.store("chr1", [("+", {"starts": np.array([2])})])
    assert not [n for n in os.listdir(cache.path) if n.startswith(".tmp-")]
    # A chromosome without its tables.json (a crashed write) isn't cached.
    os.makedirs(os.path.join(cache.path, "chr2"))
    assert cache.has("chr1") and not cache.has("chr2")
    ((strand, cols),) = cache.region("chr1", 2, 9, ("+",))
    assert strand == "+" and cols["starts"].tolist() == [5] and cols["len"].tolist() == [4]
    ((_, cols),) = cache.region("chr1", 0, 100, ("-",))
    assert cols["starts"].size == 0 and cols["len"].dtype == np.int8
    with pytest.raises(ValueError):
        cache.store("chr3", [("+", {"len": np.array([1])})])


@pytest.mark.parametrize("backend,workers", [("thread", 1), ("process", 2)])
def test_pipeline_output_is_unchanged_and_second_run_locates_nothing(
    tmp_path, monkeypatch, backend, workers
):
    chrom_sizes = [("chr1", 20_000), ("chr2", 3_000)]
    fasta = random_genome(tmp_path, chrom_sizes)
    inputs = spikes_on_zero(tmp_path, chrom_sizes, fasta)
    root = str(tmp_path / "cache")

    def run(label, **kw):
        out = {s: tmp_path / f"{label}{s}.bw" for s in "+-"}
        cli.correct_bigwigs(
            inputs, out, chrom_sizes,
            motif_site_provider=FastaMotifSiteProvider(fasta, SPECS, **kw),
            chrom_workers=workers, worker_backend=backend, chunk_size=1_500, verbose=False,
        )
        return {s: p.read_bytes() for s, p in out.items()}

    plain = run("plain")
    assert run("fill", site_cache_dir=root) == plain
    if backend == "thread":  # spawned workers wouldn't see the patch
        def no_locate(*a, **k):
            raise AssertionError("located a cached chromosome")

        monkeypatch.setattr(FastaMotifSiteProvider, "_locate", no_locate)
    assert run("hit", site_cache_dir=root) == plain


def test_cli_site_cache_option(monkeypatch, tmp_path):
    base = ["kackle", "-i", "p.bw", "-I", "m.bw", "-o", "a", "-O", "b", "-c", "c.sizes"]
    monkeypatch.setenv("KACKLE_SITE_CACHE", str(tmp_path))
    monkeypatch.setattr("sys.argv", base + ["-f", "g.fa"])
    assert cli.parse_args().site_cache == str(tmp_path)
    monkeypatch.setattr("sys.argv", base + ["-b", "s.bed"])
    assert cli.parse_args().site_cache is None  # the env default doesn't apply to -b
    monkeypatch.setattr("sys.argv", base + ["-b", "s.bed", "--site-cache", "x"])
    with pytest.raises(SystemExit):
        cli.parse_args()
    monkeypatch.delenv("KACKLE_SITE_CACHE")
    monkeypatch.setattr("sys.argv", base + ["-f", "g.fa", "--site-cache", "x"])
    assert cli.parse_args().site_cache == "x"
