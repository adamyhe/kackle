"""The numba BED6 parser gives the same anchors as a pandas table, faster."""

import bz2
import gzip

import numpy as np
import pytest
from numba import get_num_threads

import kackle.correction as cli
from kackle.bed6 import read_bed6_anchors
from kackle.cli_common import read_bed6
from kackle.motifs import locate_motif_specs
from kackle.plotting import sites_by_chrom, sites_from_bed6

from test_chunking import random_genome, spiky_bigwigs

CHROMS = ["chr1", "chr2", "chrX", "chr10_alt", "chrUn_KI270302v1"]


def _bed_text(rng, n, sort=False, crlf=False, final_newline=True, blanks=False):
    chroms = rng.choice(CHROMS, n, p=[0.4, 0.3, 0.15, 0.1, 0.05])
    if sort:
        chroms = np.sort(chroms)
    starts = rng.integers(0, 2**31 - 100, n)
    strands = rng.choice(["+", "-", "."], n, p=[0.45, 0.45, 0.1])
    lines = [
        f"{c}\t{s}\t{s + int(rng.integers(1, 9))}\tsite{i}\t{int(rng.integers(0, 1000))}\t{st}"
        for i, (c, s, st) in enumerate(zip(chroms, starts, strands))
    ]
    if blanks and lines:
        for at in sorted(rng.integers(0, len(lines), 5), reverse=True):
            lines.insert(int(at), "")
    newline = "\r\n" if crlf else "\n"
    text = newline.join(lines)
    return text + newline if final_newline and lines else text


def _reference(path):
    table = read_bed6(path)
    chroms = list(dict.fromkeys(table.chrom.astype(str)))
    return {c: {s: v[0] for s, v in d.items()} for c, d in cli.bed_anchor_index([table], chroms).items()}


def _assert_same(got, expected):
    assert list(got) == list(expected)
    for chrom in expected:
        for strand in ("+", "-"):
            a, b = got[chrom][strand], expected[chrom][strand]
            assert a.dtype == b.dtype and np.array_equal(a, b), (chrom, strand)


@pytest.mark.parametrize("trial", range(24))
def test_matches_read_bed6_and_bed_anchor_index(tmp_path, trial):
    rng = np.random.default_rng(trial)
    text = _bed_text(
        rng,
        int(rng.integers(1, 4000)),
        sort=trial % 2 == 0,
        crlf=trial % 3 == 0,
        final_newline=trial % 4 != 1,
        blanks=trial % 5 == 0,
    )
    path = tmp_path / "sites.bed6"
    path.write_text(text, newline="")
    expected = _reference(path)
    # Small blocks carry partial lines over, and an unsorted file overflows
    # the first run table, so both paths get exercised.
    for block_bytes in (1 << 20, int(rng.integers(300, 3000))):
        _assert_same(read_bed6_anchors(path, block_bytes=block_bytes), expected)
    for threads in (1, get_num_threads()):
        _assert_same(read_bed6_anchors(path, threads=threads), expected)
    got_sites, want_sites = sites_from_bed6(path), sites_by_chrom(read_bed6(path))
    assert list(got_sites) == list(want_sites)
    for chrom, by_strand in want_sites.items():
        assert set(got_sites[chrom]) == set(by_strand)
        for strand, starts in by_strand.items():
            assert got_sites[chrom][strand].dtype == starts.dtype
            assert np.array_equal(got_sites[chrom][strand], starts)


def test_many_chromosome_changes_per_slice(tmp_path):
    # Alternating chromosomes: one run per line, far past the first run table.
    lines = [f"chr{i % 3}\t{i}\t{i + 3}\tx\t0\t{'+-'[i % 2]}" for i in range(20_000)]
    path = tmp_path / "alt.bed6"
    path.write_text("\n".join(lines) + "\n")
    _assert_same(read_bed6_anchors(path, threads=1), _reference(path))


def test_extra_columns_blank_lines_and_odd_strands(tmp_path):
    path = tmp_path / "x.bed6"
    path.write_text(
        "\n"
        "chr1\t5\t8\tn\t0\t+\textra\tcols\n"
        "\r\n"
        "chr1\t9\t12\tn\t0\t-\n"
        "chr1\t20\t23\tn\t0\t+x\n"
        "chr1\t30\t33\tn\t0\t\n"
        "chr2\t40\t43\tn\t0\t*\n"
    )
    got = read_bed6_anchors(path)
    assert list(got) == ["chr1", "chr2"]
    assert got["chr1"]["+"].tolist() == [5]
    assert got["chr1"]["-"].tolist() == [12]
    assert got["chr2"]["+"].size == got["chr2"]["-"].size == 0
    starts = read_bed6_anchors(path, minus_anchor="start", dtype=np.int64)
    assert starts["chr1"]["-"].tolist() == [9] and starts["chr1"]["-"].dtype == np.int64


def test_empty_file(tmp_path):
    path = tmp_path / "empty.bed6"
    path.write_text("")
    assert read_bed6_anchors(path) == {}
    path.write_text("\n\n")
    assert read_bed6_anchors(path) == {}


@pytest.mark.parametrize("opener,suffix", [(gzip.open, ".gz"), (bz2.open, ".bz2")])
def test_compressed(tmp_path, opener, suffix):
    text = _bed_text(np.random.default_rng(5), 3000)
    plain = tmp_path / "s.bed6"
    plain.write_text(text)
    packed = tmp_path / f"s.bed6{suffix}"
    with opener(packed, "wt") as fh:
        fh.write(text)
    _assert_same(read_bed6_anchors(packed, block_bytes=2048), _reference(plain))


@pytest.mark.parametrize(
    "line,reason",
    [
        ("chr1\t5\n", "6 tab-separated fields"),
        ("chr1\t5\t8\tn\t0\n", "6 tab-separated fields"),
        ("chr1\n", "6 tab-separated fields"),
        ("\t5\t8\tn\t0\t+\n", "6 tab-separated fields"),
        ("chr1\tx\t8\tn\t0\t+\n", "integers"),
        ("chr1\t-5\t8\tn\t0\t+\n", "integers"),
        ("chr1\t5\t2147483648\tn\t0\t+\n", "integers"),
        ("chr1\t5\t99999999999999999999999\tn\t0\t+\n", "integers"),
        ("chr1\t5 \t8\tn\t0\t+\n", "integers"),
        ("track name=sites\n", "6 tab-separated fields"),
    ],
)
def test_malformed_lines_name_the_line(tmp_path, line, reason):
    path = tmp_path / "bad.bed6"
    good = "chr1\t1\t4\tn\t0\t+\n"
    path.write_text(good * 3 + line + good)
    with pytest.raises(ValueError, match=reason) as err:
        read_bed6_anchors(path)
    assert f"byte {3 * len(good)}" in str(err.value)
    assert repr(line.rstrip("\n")) in str(err.value)


def test_line_longer_than_block(tmp_path):
    path = tmp_path / "long.bed6"
    path.write_text(("chr1\t1\t4\t" + "n" * 5000 + "\t0\t+\n") * 2)
    with pytest.raises(ValueError, match="longer than"):
        read_bed6_anchors(path, block_bytes=1024)


def test_threads_are_restored(tmp_path):
    path = tmp_path / "s.bed6"
    path.write_text("chr1\t1\t4\tn\t0\t+\n")
    before = get_num_threads()
    read_bed6_anchors(path, threads=1)
    assert get_num_threads() == before
    with pytest.raises(ValueError):
        read_bed6_anchors(path, minus_anchor="middle")
    assert get_num_threads() == before


def test_correct_bigwigs_from_a_bed6_file_matches_tables(tmp_path):
    chrom_sizes = [("chr1", 20_000), ("chr2", 3_000)]
    fasta = random_genome(tmp_path, chrom_sizes)
    bws = spiky_bigwigs(tmp_path, chrom_sizes, fasta)
    (table,) = locate_motif_specs(fasta, ["TGG:0"])
    bed = tmp_path / "sites.bed6"
    table.to_csv(bed, sep="\t", header=False, index=False)
    outputs = {}
    for label, sites in (("file", {"bed6_fname": bed}), ("table", {"motif_beds": [read_bed6(bed)]})):
        out = {s: tmp_path / f"{label}{s}.bw" for s in "+-"}
        cli.correct_bigwigs(
            bws, out, chrom_sizes, threshold=5, chrom_workers=1, chunk_size=4_000,
            verbose=False, seed=3, **sites,
        )
        outputs[label] = [out[s].read_bytes() for s in "+-"]
    assert outputs["file"] == outputs["table"]
    frames = [
        cli.kmer_resample(
            bws["+"], strand="+", chroms=["chr1", "chr2"], threshold=5,
            verbose=False, seed=3, **sites,
        )
        for sites in ({"bed6_fname": bed}, {"motif_beds": [read_bed6(bed)]})
    ]
    assert frames[0].equals(frames[1])


@pytest.mark.parametrize(
    "starts",
    [
        {"+": np.array([0, 9, 10, 99, 2_999_999_999]), "-": np.array([5, 1])},
        {"-": np.array([7])},
        {"+": np.array([], dtype=np.int64)},
        {},
    ],
)
def test_bed6_bytes_matches_to_csv(starts):
    import io

    from kackle.bed6 import bed6_bytes
    from kackle.motifs import bed_from_starts

    text = io.StringIO()
    bed_from_starts("chrUn_KI270302v1", "tgGaa", starts).to_csv(
        text, sep="\t", header=False, index=False
    )
    assert bed6_bytes("chrUn_KI270302v1", "tgGaa", starts) == text.getvalue().encode()


def test_clis_and_workers_do_not_import_pandas():
    # Every spawned worker imports kackle.correction; pandas would add about
    # 0.3 s to each. Only the DataFrame APIs import it.
    import subprocess
    import sys

    code = (
        "import sys, kackle.correction, kackle.plotting, kackle.adapter;"
        "assert 'pandas' not in sys.modules, 'pandas imported'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
