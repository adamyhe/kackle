"""Parse BED6 site files straight into per-chromosome, per-strand anchor arrays.

The pipelines only need one position per site: ``start`` on the plus strand
and, for correction, ``end`` on the minus strand. Building a six-column pandas
table first took about 20 s and 4 GB for a 107M-row hg38 file; this reader
parses the file in parallel with numba, keeps only the anchors, and takes
about 2.5 s and 1.2 GB (most of it the anchors themselves).

The file is read in blocks. In each block, one pass counts the lines in each
of a few slices per thread, and a second parses every slice in parallel into
known row offsets. Chromosome names stay out of numba: a slice records a
"run" whenever a line's chrom field differs from the previous line's, and
the runs' names are mapped to ids in one vectorized step per block. A sorted
BED has a handful of runs per slice; an unsorted one still works, just
slower. Rows are then grouped stably by (chromosome, strand), so anchors keep
their file order, exactly as grouping a :func:`kackle.cli_common.read_bed6`
table would.
"""

import bz2
import gzip
import lzma
import os

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

TAB, NL, CR = 9, 10, 13
PLUS, MINUS, OTHER = 0, 1, 2
STRANDS = 3  # keys are chrom_id * STRANDS + strand code

BAD_FIELDS, BAD_INT, TOO_MANY_RUNS = 1, 2, 3
_ERRORS = {
    BAD_FIELDS: "expected 6 tab-separated fields",
    BAD_INT: "start and end must be integers in [0, 2^31)",
}

BLOCK_BYTES = 256 << 20
_INITIAL_RUNS = 1024
_OPENERS = {".gz": gzip.open, ".bgz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}


@njit(cache=True)
def _last_newline(buf, n):
    for i in range(n - 1, -1, -1):
        if buf[i] == NL:
            return i
    return -1


@njit(cache=True)
def _slice_bounds(buf, n, parts):
    """Cut ``buf[:n]`` into ``parts`` slices that each start at a line start."""
    bounds = np.empty(parts + 1, np.int64)
    bounds[0] = 0
    for p in range(1, parts):
        i = max(n * p // parts, bounds[p - 1])
        while 0 < i < n and buf[i - 1] != NL:
            i += 1
        bounds[p] = i
    bounds[parts] = n
    return bounds


@njit(cache=True)
def _line_end(buf, i, hi):
    while i < hi and buf[i] != NL:
        i += 1
    return i


@njit(cache=True)
def _is_blank(buf, line, eol):
    # Empty lines (and bare "\r" from CRLF files) are skipped, as pandas does.
    return eol == line or (eol == line + 1 and buf[line] == CR)


@njit(parallel=True, cache=True)
def _count_lines(buf, bounds):
    parts = len(bounds) - 1
    counts = np.zeros(parts, np.int64)
    for p in prange(parts):
        i, hi = bounds[p], bounds[p + 1]
        c = 0
        while i < hi:
            eol = _line_end(buf, i, hi)
            if not _is_blank(buf, i, eol):
                c += 1
            i = eol + 1
        counts[p] = c
    return counts


@njit(cache=True)
def _parse_int(buf, i, eol):
    """A decimal int in ``[0, 2^31)`` at ``buf[i:]``: ``(value, next index, ok)``."""
    v = 0
    start = i
    while i < eol and 48 <= buf[i] <= 57 and v <= 2147483647:
        v = v * 10 + (buf[i] - 48)
        i += 1
    return v, i, i > start and v <= 2147483647


@njit(cache=True)
def _field_end_error(buf, j, eol, ok):
    """Error code for an int field that should end in a tab at ``buf[j]``."""
    if ok and j == eol:
        return BAD_FIELDS
    if not ok or buf[j] != TAB:
        return BAD_INT
    return 0


@njit(parallel=True, cache=True)
def _parse(buf, bounds, offsets, use_end, anchors, strands, run_row, run_pos, run_len,
           run_count, errors):
    """Parse slice ``p`` into rows ``offsets[p]:offsets[p + 1]``.

    ``anchors[row]`` is ``start``, or ``end`` for minus-strand rows when
    ``use_end``. ``run_*[p, r]`` give run ``r``'s first row and its chrom
    field's byte position and length. ``errors[p]`` is ``(code, line start)``
    of the slice's first bad line.
    """
    parts = len(bounds) - 1
    max_runs = run_row.shape[1]
    for p in prange(parts):
        row = offsets[p]
        i, hi = bounds[p], bounds[p + 1]
        nruns = 0
        prev_pos = 0
        prev_len = -1
        while i < hi:
            line = i
            eol = _line_end(buf, i, hi)
            i = eol + 1
            if _is_blank(buf, line, eol):
                continue
            if buf[eol - 1] == CR:
                eol -= 1
            j = line
            while j < eol and buf[j] != TAB:
                j += 1
            clen = j - line
            if clen == 0 or j == eol:
                errors[p, 0] = BAD_FIELDS
                errors[p, 1] = line
                break
            same = clen == prev_len
            if same:
                for k in range(clen):
                    if buf[line + k] != buf[prev_pos + k]:
                        same = False
                        break
            if not same:
                if nruns == max_runs:
                    errors[p, 0] = TOO_MANY_RUNS
                    errors[p, 1] = line
                    break
                run_row[p, nruns] = row
                run_pos[p, nruns] = line
                run_len[p, nruns] = clen
                nruns += 1
                prev_pos = line
                prev_len = clen
            start, j, ok = _parse_int(buf, j + 1, eol)
            code = _field_end_error(buf, j, eol, ok)
            if code:
                errors[p, 0] = code
                errors[p, 1] = line
                break
            end, j, ok = _parse_int(buf, j + 1, eol)
            code = _field_end_error(buf, j, eol, ok)
            if code:
                errors[p, 0] = code
                errors[p, 1] = line
                break
            tabs = 0  # skip name and score
            j += 1
            while j < eol and tabs < 2:
                if buf[j] == TAB:
                    tabs += 1
                j += 1
            if tabs < 2:
                errors[p, 0] = BAD_FIELDS
                errors[p, 1] = line
                break
            # The strand field is exactly "+" or "-"; anything else is kept
            # out of both strands, as an "==" filter on a table would.
            s = OTHER
            if j + 1 == eol or (j + 1 < eol and buf[j + 1] == TAB):
                if buf[j] == 43:
                    s = PLUS
                elif buf[j] == 45:
                    s = MINUS
            strands[row] = s
            anchors[row] = end if (use_end and s == MINUS) else start
            row += 1
        run_count[p] = nruns


@njit(cache=True)
def _gather_names(buf, run_pos, run_len, width):
    names = np.zeros((len(run_pos), width), np.uint8)
    for r in range(len(run_pos)):
        for k in range(run_len[r]):
            names[r, k] = buf[run_pos[r] + k]
    return names


@njit(parallel=True, cache=True)
def _row_keys(strands, run_row, run_end, run_id):
    keys = np.empty(len(strands), np.int64)
    for r in prange(len(run_row)):
        base = run_id[r] * STRANDS
        for row in range(run_row[r], run_end[r]):
            keys[row] = base + strands[row]
    return keys


@njit(cache=True)
def _group(keys, n_keys, anchors):
    """Stable counting sort of ``anchors`` by key: ``(grouped, key starts)``."""
    starts = np.zeros(n_keys + 1, np.int64)
    for k in keys:
        starts[k + 1] += 1
    starts = np.cumsum(starts)
    fill = starts[:-1].copy()
    grouped = np.empty(len(anchors), anchors.dtype)
    for i in range(len(keys)):
        k = keys[i]
        grouped[fill[k]] = anchors[i]
        fill[k] += 1
    return grouped, starts


def _fill(fh, view):
    got = 0
    while got < len(view):
        k = fh.readinto(view[got:])
        if not k:
            break
        got += k
    return got


def _open(path):
    opener = _OPENERS.get(os.path.splitext(path)[1].lower())
    return opener(path, "rb") if opener else open(path, "rb", buffering=0)


class _Block:
    """Parse one block of whole lines into keys and anchors."""

    def __init__(self, buf, n, parts, use_end, dtype):
        self.buf, self.n = buf, n
        self.bounds = _slice_bounds(buf, n, parts)
        counts = _count_lines(buf, self.bounds)
        self.offsets = np.concatenate([[0], np.cumsum(counts)])
        self.rows = int(self.offsets[-1])
        capacity = _INITIAL_RUNS
        while True:
            self._parse(parts, capacity, use_end, dtype)
            if not (self.errors[:, 0] == TOO_MANY_RUNS).any():
                break
            # Unsorted input: give every slice room for a run per line.
            capacity = max(int(counts.max()), capacity + 1)

    def _parse(self, parts, capacity, use_end, dtype):
        self.anchors = np.empty(self.rows, dtype)
        self.strands = np.empty(self.rows, np.int8)
        self.run_row = np.empty((parts, capacity), np.int64)
        self.run_pos = np.empty((parts, capacity), np.int64)
        self.run_len = np.empty((parts, capacity), np.int64)
        self.run_count = np.zeros(parts, np.int64)
        self.errors = np.zeros((parts, 2), np.int64)
        _parse(self.buf, self.bounds, self.offsets, use_end, self.anchors, self.strands,
               self.run_row, self.run_pos, self.run_len, self.run_count, self.errors)

    def first_error(self, file_pos, path):
        bad = np.flatnonzero(self.errors[:, 0])
        if not len(bad):
            return None
        code, pos = (int(v) for v in self.errors[bad[0]])
        eol = _line_end(self.buf, pos, self.n)
        text = bytes(self.buf[pos:eol]).decode(errors="replace").rstrip("\r")
        return ValueError(
            f"{path}: bad BED6 line at byte {file_pos + pos} "
            f"({_ERRORS[code]}): {text!r}"
        )

    def keys(self, chrom_ids):
        """Row keys, adding newly seen chromosomes to ``chrom_ids`` in file order."""
        take = [slice(0, c) for c in self.run_count]
        run_row = np.concatenate([r[t] for r, t in zip(self.run_row, take)])
        run_pos = np.concatenate([r[t] for r, t in zip(self.run_pos, take)])
        run_len = np.concatenate([r[t] for r, t in zip(self.run_len, take)])
        if not len(run_row):
            return np.empty(0, np.int64)
        width = int(run_len.max())
        names = _gather_names(self.buf, run_pos, run_len, width).view(f"S{width}").ravel()
        unique, first, inverse = np.unique(names, return_index=True, return_inverse=True)
        lut = np.empty(len(unique), np.int64)
        for u in np.argsort(first, kind="stable"):
            lut[u] = chrom_ids.setdefault(unique[u].decode(), len(chrom_ids))
        run_end = np.append(run_row[1:], self.rows)
        return _row_keys(self.strands, run_row, run_end, lut[inverse])


def read_bed6_anchors(path, minus_anchor="end", dtype=np.int32, threads=None,
                      block_bytes=BLOCK_BYTES):
    """``{chrom: {"+": anchors, "-": anchors}}`` from a BED6 file.

    Plus-strand anchors are ``start``; minus-strand anchors are ``end`` (or
    ``start`` with ``minus_anchor="start"``). Chromosomes are in first-seen
    order, every chromosome has both strands (possibly empty), and anchors
    keep their file order. Rows whose strand is neither ``+`` nor ``-`` are
    skipped. ``.gz``, ``.bgz``, ``.bz2`` and ``.xz`` files are decompressed
    on the fly. ``threads`` sets numba's thread count for the parse (default:
    the current setting).

    Raises ``ValueError`` naming the first malformed line: fewer than six
    fields, or a ``start``/``end`` that isn't an integer in ``[0, 2^31)``.
    """
    if minus_anchor not in {"start", "end"}:
        raise ValueError("minus_anchor must be 'start' or 'end'")
    path = os.fspath(path)
    before = get_num_threads()
    if threads is not None:
        set_num_threads(int(threads))
    try:
        return _read(path, minus_anchor == "end", np.dtype(dtype), block_bytes)
    finally:
        set_num_threads(before)


def _read(path, use_end, dtype, block_bytes):
    parts = 4 * get_num_threads()
    chrom_ids = {}
    pieces = []
    buf = np.empty(block_bytes, np.uint8)
    carry = 0
    file_pos = 0
    with _open(path) as fh:
        while True:
            n = carry + _fill(fh, memoryview(buf)[carry:])
            eof = n < block_bytes
            cut = n if eof else _last_newline(buf, n) + 1
            if cut == 0:
                if eof:
                    break
                raise ValueError(f"{path}: a BED6 line is longer than {block_bytes} bytes")
            block = _Block(buf, cut, parts, use_end, dtype)
            error = block.first_error(file_pos, path)
            if error is not None:
                raise error
            keys = block.keys(chrom_ids)
            pieces.append(_group(keys, len(chrom_ids) * STRANDS, block.anchors))
            del block, keys
            if eof:
                break
            buf[: n - cut] = buf[cut:n]
            carry = n - cut
            file_pos += cut
    del buf
    empty = np.empty(0, dtype)
    out = {}
    for chrom, cid in chrom_ids.items():
        out[chrom] = {}
        for strand, code in (("+", PLUS), ("-", MINUS)):
            k = cid * STRANDS + code
            parts_k = [g[st[k] : st[k + 1]] for g, st in pieces if k + 1 < len(st)]
            parts_k = [a for a in parts_k if len(a)]
            if not parts_k:
                out[chrom][strand] = empty
            elif len(parts_k) == 1:
                out[chrom][strand] = parts_k[0].copy()  # don't pin the block
            else:
                out[chrom][strand] = np.concatenate(parts_k)
    return out


@njit(cache=True)
def _digits(v):
    n = 1
    while v >= 10:
        v //= 10
        n += 1
    return n


@njit(cache=True)
def _write_int(out, i, v):
    n = _digits(v)
    for k in range(n - 1, -1, -1):
        out[i + k] = 48 + v % 10
        v //= 10
    return i + n


@njit(parallel=True, cache=True)
def _format_rows(starts, length, prefix, suffix):
    """``prefix start \\t start+length suffix`` per row, as bytes."""
    n = len(starts)
    sizes = np.empty(n + 1, np.int64)
    sizes[0] = 0
    for r in prange(n):
        sizes[r + 1] = (len(prefix) + _digits(starts[r]) + 1
                        + _digits(starts[r] + length) + len(suffix))
    offsets = np.cumsum(sizes)
    out = np.empty(offsets[-1], np.uint8)
    for r in prange(n):
        i = offsets[r]
        out[i : i + len(prefix)] = prefix
        i = _write_int(out, i + len(prefix), starts[r])
        out[i] = TAB
        i = _write_int(out, i + 1, starts[r] + length)
        out[i : i + len(suffix)] = suffix
    return out


def bed6_bytes(chrom, motif, starts):
    """BED6 lines for ``{strand: starts}`` (plus rows first), as one bytes object.

    Rows are ``chrom, start, start + len(motif), MOTIF, 0, strand``: the same
    text as writing :func:`kackle.motifs.bed_from_starts` with
    ``to_csv(sep="\\t", header=False, index=False)``, without building a table.
    """
    motif = motif.upper()
    chunks = []
    for strand in ("+", "-"):
        strand_starts = np.asarray(starts.get(strand, ()), dtype=np.int64)
        if strand_starts.size == 0:
            continue
        if strand_starts.min() < 0:
            raise ValueError("motif starts must be >= 0")
        prefix = np.frombuffer(f"{chrom}\t".encode(), np.uint8)
        suffix = np.frombuffer(f"\t{motif}\t0\t{strand}\n".encode(), np.uint8)
        chunks.append(_format_rows(strand_starts, len(motif), prefix, suffix).tobytes())
    return b"".join(chunks)
