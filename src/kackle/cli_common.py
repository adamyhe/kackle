"""Shared command-line helpers for kackle entry points."""

import argparse

import numpy as np

from kackle.bigwig import bigwig_chrom_sizes


DEFAULT_MOTIFS = ("TGG:0", "TGGAA:1")


class KackleArgumentFormatter(
    argparse.RawDescriptionHelpFormatter,
):
    """Format CLI help with preserved examples and useful defaults only."""

    def _get_help_string(self, action):
        """Append defaults for meaningful optional values."""
        help_text = action.help
        if help_text is argparse.SUPPRESS:
            return help_text
        if "%(default)" in help_text:
            return help_text
        if action.default not in (argparse.SUPPRESS, None, False):
            return f"{help_text} (default: %(default)s)"
        return help_text


def read_bed6(bed6_fname):
    """Read a BED6 file with kmer candidate sites.

    ``chrom``, ``name`` and ``strand`` are categorical: a genome-wide site
    table repeats a few values hundreds of millions of times, and strings
    would take about twice the memory.
    """
    import pandas as pd  # only the DataFrame APIs need pandas

    return pd.read_csv(
        bed6_fname,
        sep="\t",
        header=None,
        names=["chrom", "start", "end", "name", "score", "strand"],
        dtype={
            "chrom": "category",
            "start": np.int32,
            "end": np.int32,
            "name": "category",
            "score": np.int32,
            "strand": "category",
        },
    )


def sorted_unique(values, return_counts=False):
    """``np.unique`` (sorted), by sorting.

    NumPy 2.4's ``np.unique`` hashes first and was about 40 times slower on
    the tens of millions of anchors a chromosome can have.
    """
    values = np.sort(np.asarray(values))
    first = np.empty(values.shape[0], dtype=bool)
    if values.shape[0]:
        first[0] = True
        np.not_equal(values[1:], values[:-1], out=first[1:])
    unique = values[first]
    if not return_counts:
        return unique
    starts = np.flatnonzero(first)
    return unique, np.diff(np.append(starts, values.shape[0]))


def read_chrom_sizes(chrom_sizes_fname):
    """Read a two-column chromosome sizes file."""
    chrom_sizes = []
    with open(chrom_sizes_fname) as fh:
        for line_number, line in enumerate(fh, 1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            fields = line.split("\t")
            try:
                chrom_sizes.append((fields[0], int(fields[1])))
            except (IndexError, ValueError):
                raise ValueError(
                    f"{chrom_sizes_fname}, line {line_number}: expected "
                    f"'CHROM<tab>SIZE', got {line!r}"
                ) from None
    return chrom_sizes


def bigwig_chrom_names(bw_fname):
    """Return chromosome names present in a bigWig."""
    return list(bigwig_chrom_sizes(bw_fname))


def intersect_ordered(items, *chrom_name_sets, key=None):
    """Filter ordered items to chromosomes present in every supplied source."""
    if key is None:
        key = lambda item: item
    common = {key(item) for item in items}
    for chrom_names in chrom_name_sets:
        common &= set(chrom_names)
    return [item for item in items if key(item) in common]
