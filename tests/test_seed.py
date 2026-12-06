"""Seeded, keyed random draws: reproducible output whatever the chunking or workers."""

import numpy as np
import pytest
from numba import njit

import kackle.correction as cli
from kackle.adapter import AdapterSiteProvider
from kackle.bigwig import read_chrom_values
from kackle.computation import keyed_composition, keyed_poisson, keyed_uniform
from kackle.motifs import FastaMotifSiteProvider

from test_chunking import SPECS, random_genome, spiky_bigwigs

CHROM_SIZES = [("chr1", 20_000), ("chr2", 3_000), ("chr3", 12_000)]


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("seed")
    fasta = random_genome(tmp, CHROM_SIZES)
    return tmp, fasta, spiky_bigwigs(tmp, CHROM_SIZES, fasta)


def _run(inputs, label, provider="motif", **kwargs):
    tmp, fasta, bws = inputs
    out = {strand: tmp / f"{label}{strand}.bw" for strand in ("+", "-")}
    if provider == "adapter":
        sites = AdapterSiteProvider(fasta)
    else:
        sites = FastaMotifSiteProvider(fasta, SPECS)
    options = dict(
        threshold=5, chrom_workers=1, worker_backend="thread", chunk_size=0,
        verbose=False, seed=7,
    )
    options.update(kwargs)
    cli.correct_bigwigs(bws, out, CHROM_SIZES, motif_site_provider=sites, **options)
    return {strand: path.read_bytes() for strand, path in out.items()}, out


@pytest.mark.parametrize(
    "provider,resample", [("motif", "base"), ("motif", "window"), ("adapter", "base")]
)
def test_same_seed_same_output_whatever_the_chunking_and_workers(inputs, provider, resample):
    # The real kernels, not a deterministic stand-in: chunked == whole holds
    # draw for draw once draws are keyed by position.
    whole, whole_paths = _run(inputs, f"whole-{provider}-{resample}", provider, resample=resample)
    variants = {
        "chunked": dict(chunk_size=1_500),
        "chunked-threads": dict(chunk_size=1_500, chrom_workers=3),
        "chunked-processes": dict(chunk_size=2_000, chrom_workers=2, worker_backend="process"),
    }
    for name, options in variants.items():
        got, _ = _run(inputs, f"{name}-{provider}-{resample}", provider, resample=resample, **options)
        assert got == whole, name
    _, _, bws = inputs
    changed = sum(
        int((read_chrom_values(whole_paths[s], c) != np.abs(read_chrom_values(bws[s], c))).sum())
        for s in ("+", "-")
        for c, _ in CHROM_SIZES
    )
    assert changed > 100  # draws actually happened


def test_seeds_differ_and_unseeded_runs_differ(inputs):
    a, _ = _run(inputs, "a", seed=1)
    b, _ = _run(inputs, "b", seed=2)
    c, _ = _run(inputs, "c", seed=None)
    d, _ = _run(inputs, "d", seed=None)
    assert a != b
    assert c != d


def test_kmer_resample_matches_correct_bigwigs_strand(inputs):
    tmp, fasta, bws = inputs
    _, out = _run(inputs, "both", seed=11)
    for strand in ("+", "-"):
        frame = cli.kmer_resample(
            bws[strand], motif_site_provider=FastaMotifSiteProvider(fasta, SPECS),
            strand=strand, chroms=[c for c, _ in CHROM_SIZES], threshold=5,
            verbose=False, seed=11,
        )
        for chrom, _ in CHROM_SIZES:
            expected = read_chrom_values(out[strand], chrom)
            rows = frame[frame.chrom == chrom]
            got = np.zeros_like(expected)
            got[rows.start.to_numpy()] = rows.value.to_numpy()
            assert np.array_equal(got, expected)


def test_draw_keys_differ_by_seed_chrom_strand_and_pass():
    keys = {
        cli.draw_key(seed, chrom, strand, p)
        for seed in (0, 1)
        for chrom in ("chr1", "chr2")
        for strand in ("+", "-")
        for p in (0, 1)
    }
    assert len(keys) == 16
    assert cli.draw_key(3, "chr1", "+", 0) == cli.draw_key(3, "chr1", "+", 0)


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_resolve_seed_rejects_bad_seeds(bad):
    with pytest.raises(ValueError):
        cli.resolve_seed(bad)


def test_cli_seed(monkeypatch, capsys):
    base = ["kackle", "-i", "p.bw", "-I", "m.bw", "-f", "g.fa", "-o", "o.p", "-O", "o.m", "-c", "c"]
    monkeypatch.setattr("sys.argv", base + ["--seed", "42"])
    assert cli.parse_args().seed == 42
    monkeypatch.setattr("sys.argv", base)
    assert cli.parse_args().seed is None
    monkeypatch.setattr("sys.argv", base + ["--seed", "-3"])
    with pytest.raises(SystemExit):
        cli.parse_args()
    assert "integer >= 0" in capsys.readouterr().err


@njit
def _poisson_draws(mean, n):
    out = np.empty(n, np.int64)
    for i in range(n):
        out[i] = keyed_poisson(mean, np.uint64(5), i)
    return out


@njit
def _uniform_draws(n):
    out = np.empty(n)
    for i in range(n):
        out[i] = keyed_uniform(np.uint64(9), i, 0)
    return out


@njit
def _compositions(total, width, n):
    out = np.empty((n, width), np.int64)
    for i in range(n):
        out[i] = keyed_composition(total, width, np.uint64(2), i)
    return out


def test_keyed_uniform_is_uniform_on_open_interval():
    u = _uniform_draws(400_000)
    assert 0.0 < u.min() and u.max() < 1.0
    counts = np.histogram(u, bins=20, range=(0, 1))[0]
    assert np.abs(counts - 20_000).max() < 5 * np.sqrt(20_000)


@pytest.mark.parametrize("mean", [0.0, 0.3, 4.0, 9.9, 10.0, 60.0, 2_000.0])
def test_keyed_poisson_moments(mean):
    n = 400_000
    x = _poisson_draws(mean, n)
    if mean == 0:
        assert (x == 0).all()
        return
    assert abs(x.mean() - mean) < 5 * np.sqrt(mean / n)
    assert abs(x.var() - mean) < 5 * np.sqrt((mean + 2 * mean**2) / n)


@pytest.mark.parametrize("total,width", [(0, 6), (1, 1), (9, 10), (120, 10), (40, 23)])
def test_keyed_composition_is_dirichlet_multinomial(total, width):
    # Dirichlet-multinomial(total, ones(width)): every part has mean
    # total / width and variance total (1/w)(1 - 1/w)(total + w) / (1 + w).
    n = 100_000
    c = _compositions(total, width, n)
    assert (c.sum(axis=1) == total).all() and (c >= 0).all()
    mean = total / width
    var = total * (1 / width) * (1 - 1 / width) * (total + width) / (1 + width)
    for col in {0, width // 2, width - 1}:
        assert abs(c[:, col].mean() - mean) < 5 * np.sqrt(var / n) + 1e-12
        if var:
            assert abs(c[:, col].var() / var - 1) < 0.05


_DRAWS = """
import numpy as np, sys
from kackle.computation import correct_artifact_bases, correct_kmers, keyed_poisson
rng = np.random.default_rng(0)
sig = rng.integers(0, 4, 3000).astype(np.int32)
st = np.arange(50, 2900, 37).astype(np.int32)
sig[st - 1] += 300
a = correct_artifact_bases(sig, st, 10, 10, "+", 1, np.uint64(123456789012345678), 1000)
b = correct_kmers(sig, st, 10, 5, 10, "+", 1, np.uint64(2**63 + 5), 1000)
p = [keyed_poisson(m, np.uint64(99), 7) for m in (0.5, 5.0, 50.0, 5000.0)]
sys.stdout.write(" ".join(map(str, np.concatenate([a, b, p]).tolist())))
"""


def test_unjitted_draws_match_jitted_draws():
    # scripts/compare_versions exact mode runs the kernels as plain Python.
    import os
    import subprocess
    import sys

    def run(disable):
        env = {**os.environ, "NUMBA_DISABLE_JIT": "1" if disable else "0"}
        return subprocess.run(
            [sys.executable, "-W", "error::RuntimeWarning", "-c", _DRAWS],
            env=env, capture_output=True, text=True, check=True,
        ).stdout

    jitted = run(False)
    assert jitted == run(True)
    assert len(set(jitted.split())) > 3
