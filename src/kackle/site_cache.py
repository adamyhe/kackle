"""On-disk cache of located sites, one per genome and site configuration.

Locating motif or adapter sites doesn't depend on the sample, so a run over
many samples of one genome can locate them once. ``SiteCache`` stores each
chromosome's sites as ``.npy`` arrays and serves regions of them by binary
search over memory-mapped starts, so a chunk reads only its own sites.

A cache entry is a directory under the cache root, named by a hash of

- the provider's site configuration (``identity``), e.g. the motif specs, or
  the adapter and its minimum match lengths, i.e. everything location depends
  on (not thresholds or tiers, which are applied after loading);
- a hash of the FASTA's contents (:func:`fasta_fingerprint`), so a copy of
  the same FASTA (e.g. to node-local scratch) hits the same entry, while a
  differently masked one doesn't. Hashes are remembered under ``fasta/``
  by path, size, inode and modification time, so a file is hashed once
  (about 1 s for hg38 on 8 threads, from the page cache);
- ``FORMAT``, bumped whenever the format or the matchers' output changes.

Each chromosome is one subdirectory, written to a temporary name and renamed
into place, so concurrent runs (e.g. a Slurm array) never see a partial one;
if two build the same chromosome, one rename wins and the other is dropped.

A chromosome's sites are a list of *tables*, ``(strand, {name: array})``,
whose ``"starts"`` column is sorted and whose other columns (e.g. adapter
match lengths) are aligned with it. The provider decides what the tables
are and how to turn them back into its ``starts_for_region`` output.
"""

import hashlib
import json
import os
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import numpy as np

#: Bump when the stored format, or what the matchers report, changes.
FORMAT = 1
_PIECE = 64 << 20
_BLOCK = 16 << 20
_HASH_THREADS = 8


def _hash_range(path, lo, hi):
    digest = hashlib.sha1()
    fd = os.open(path, os.O_RDONLY)
    try:
        while lo < hi:
            block = os.pread(fd, min(_BLOCK, hi - lo), lo)
            if not block:
                break
            digest.update(block)
            lo += len(block)
    finally:
        os.close(fd)
    return digest.digest()


def fasta_fingerprint(fasta_fname, memo_dir=None):
    """Content hash of a FASTA file (SHA-1 of the SHA-1s of its 64 MB pieces).

    Pieces are hashed on ``_HASH_THREADS`` threads. With ``memo_dir``, the
    result is remembered there under the file's path, size, inode and
    modification time, so each copy of a FASTA is hashed once.
    """
    path = os.path.abspath(fasta_fname)
    st = os.stat(path)
    memo = None
    if memo_dir is not None:
        stat_key = f"{path}\0{st.st_size}\0{st.st_ino}\0{st.st_mtime_ns}"
        memo = os.path.join(memo_dir, hashlib.sha1(stat_key.encode()).hexdigest())
        try:
            with open(memo) as f:
                return f.read().strip()
        except OSError:
            pass
    pieces = [(lo, min(lo + _PIECE, st.st_size)) for lo in range(0, st.st_size, _PIECE)]
    with ThreadPoolExecutor(_HASH_THREADS) as pool:
        digests = list(pool.map(lambda r: _hash_range(path, *r), pieces))
    digest = hashlib.sha1(str(st.st_size).encode() + b"".join(digests)).hexdigest()
    if memo is not None:
        try:
            os.makedirs(memo_dir, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=memo_dir, prefix=".tmp-")
            with os.fdopen(fd, "w") as f:
                f.write(digest)
            os.replace(tmp, memo)
        except OSError:
            pass  # memoizing is best effort (e.g. a read-only cache)
    return digest


def _bound(starts, value):
    """``searchsorted(starts, value)``, without casting a memory-mapped ``starts``."""
    info = np.iinfo(starts.dtype)
    if value <= info.min:
        return 0
    if value > info.max:
        return starts.size
    return int(np.searchsorted(starts, starts.dtype.type(value)))


class SiteCache:
    """Per-chromosome site tables for one genome and site configuration.

    ``identity`` is a JSON-serializable dict describing what the sites depend
    on, besides the FASTA. Instances pickle without their open memory maps,
    so they can be sent to spawned workers.
    """

    def __init__(self, root, fasta_fname, identity):
        self.root = os.fspath(root)
        self.identity = dict(identity)
        fasta = fasta_fingerprint(fasta_fname, os.path.join(self.root, "fasta"))
        key = {"format": FORMAT, "fasta": fasta, **self.identity}
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
        self.path = os.path.join(self.root, f"{self.identity.get('kind', 'sites')}-{digest}")
        self._meta = {**key, "fasta_fname": os.path.abspath(fasta_fname)}
        self._init_runtime()

    def _init_runtime(self):
        self._lock = threading.Lock()
        self._loaded = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["_lock"], state["_loaded"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._init_runtime()

    def _chrom_dir(self, chrom):
        return os.path.join(self.path, quote(chrom, safe=""))

    def has(self, chrom):
        """Whether ``chrom`` has been stored."""
        return chrom in self._loaded or os.path.isfile(
            os.path.join(self._chrom_dir(chrom), "tables.json")
        )

    def store(self, chrom, tables):
        """Write one chromosome's tables atomically; a no-op if another run got there first."""
        os.makedirs(self.path, exist_ok=True)
        meta = os.path.join(self.path, "cache.json")
        if not os.path.exists(meta):
            fd, tmp = tempfile.mkstemp(dir=self.path, prefix=".cache.json.")
            with os.fdopen(fd, "w") as f:
                json.dump(self._meta, f, indent=1, sort_keys=True)
            os.replace(tmp, meta)
        tmp = tempfile.mkdtemp(dir=self.path, prefix=".tmp-")
        try:
            layout = []
            for j, (strand, columns) in enumerate(tables):
                names = list(columns)
                if names[0] != "starts":
                    raise ValueError("a table's first column must be 'starts'")
                for name in names:
                    arr = np.asarray(columns[name])
                    if name == "starts":
                        if arr.size and arr[-1] >= 1 << 32:
                            arr = arr.astype(np.int64)
                        else:
                            arr = arr.astype(np.uint32)
                    np.save(os.path.join(tmp, f"{j}.{name}.npy"), arr)
                layout.append({"strand": strand, "columns": names})
            # tables.json last: its presence marks the chromosome complete.
            with open(os.path.join(tmp, "tables.json"), "w") as f:
                json.dump(layout, f)
            try:
                os.rename(tmp, self._chrom_dir(chrom))
            except OSError:
                if not self.has(chrom):
                    raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _tables(self, chrom):
        with self._lock:
            tables = self._loaded.get(chrom)
            if tables is None:
                d = self._chrom_dir(chrom)
                with open(os.path.join(d, "tables.json")) as f:
                    layout = json.load(f)
                tables = [
                    (
                        t["strand"],
                        {
                            name: np.load(os.path.join(d, f"{j}.{name}.npy"), mmap_mode="r")
                            for name in t["columns"]
                        },
                    )
                    for j, t in enumerate(layout)
                ]
                self._loaded[chrom] = tables
        return tables

    def region(self, chrom, start, end, strands):
        """Tables restricted to sites starting in ``[start, end)``, as in-memory copies.

        Tables of strands not in ``strands`` come back empty. Starts are int64.
        """
        out = []
        for strand, columns in self._tables(chrom):
            starts = columns["starts"]
            if strand in strands:
                lo, hi = _bound(starts, start), _bound(starts, end)
            else:
                lo = hi = 0
            sliced = {name: np.array(col[lo:hi]) for name, col in columns.items()}
            sliced["starts"] = sliced["starts"].astype(np.int64)
            out.append((strand, sliced))
        return out


class CachedSitesMixin:
    """``site_cache_dir`` support for site providers.

    A provider sets ``site_cache_dir`` and ``fasta_fname``, calls
    ``_init_site_cache()`` at construction, and implements:

    - ``_site_identity()``: the ``SiteCache`` identity;
    - ``_live_tables(chrom)``: the chromosome's tables, located from the FASTA;
    - ``_from_tables(tables)``: its ``starts_for_region`` output from tables.

    ``starts_for_region`` returns ``_cached(...)`` when it isn't ``None``.
    Chromosomes not in the cache are located from the FASTA as usual, so a
    run that never calls ``prepare_site_cache`` is correct, just not faster.
    """

    def _init_site_cache(self):
        self._site_cache = (
            None
            if self.site_cache_dir is None
            else SiteCache(self.site_cache_dir, self.fasta_fname, self._site_identity())
        )

    def _cached(self, chrom, start, end, strands):
        cache = self._site_cache
        if cache is None or not cache.has(chrom):
            return None
        return self._from_tables(cache.region(chrom, start, end, strands))

    def prepare_site_cache(self, chroms, verbose=False):
        """Locate and store the chromosomes of ``chroms`` not cached yet."""
        cache = self._site_cache
        if cache is None:
            return
        missing = [chrom for chrom in chroms if not cache.has(chrom)]
        if verbose:
            print(
                f"Site cache {cache.path}: {len(chroms) - len(missing)} of "
                f"{len(chroms)} chromosomes cached"
                + (f", locating {len(missing)}." if missing else ".")
            )
        for chrom in missing:
            cache.store(chrom, self._live_tables(chrom))


class GenomeCache:
    """On-disk 2-bit packed genome, for ``kackle-scan --genome-cache``.

    ``kackle-scan`` detects sites from the whole sequence of every chromosome,
    and parsing the FASTA costs far more than detecting them. So this caches
    the sequence rather than the sites: per chromosome, the bases packed 4 to
    a byte (:func:`kackle.computation.pack_codes`) plus the runs of
    non-A/C/G/T bases (:func:`kackle.computation.n_runs`). That's about a
    quarter byte per base (~0.75 GB for hg38), and it serves any candidate
    list or k.

    An entry is named by the FASTA's content hash (:func:`fasta_fingerprint`,
    memoized under ``fasta/`` as for :class:`SiteCache`) and ``FORMAT``. Each
    chromosome is written to a temporary directory and renamed into place, so
    concurrent runs never see a partial one.
    """

    FORMAT = 1

    def __init__(self, root, fasta_fname):
        self.root = os.fspath(root)
        fasta = fasta_fingerprint(fasta_fname, os.path.join(self.root, "fasta"))
        key = {"format": self.FORMAT, "fasta": fasta, "kind": "genome2bit"}
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
        self.path = os.path.join(self.root, f"genome2bit-{digest}")
        self._meta = {**key, "fasta_fname": os.path.abspath(fasta_fname)}

    def _chrom_dir(self, chrom):
        return os.path.join(self.path, quote(chrom, safe=""))

    def has(self, chrom):
        return os.path.isfile(os.path.join(self._chrom_dir(chrom), "length"))

    def load(self, chrom):
        """``(packed, runs, length)`` read into memory, or ``None`` if not cached."""
        d = self._chrom_dir(chrom)
        try:
            with open(os.path.join(d, "length")) as f:
                length = int(f.read())
        except OSError:
            return None
        return np.load(os.path.join(d, "packed.npy")), np.load(os.path.join(d, "runs.npy")), length

    def store(self, chrom, codes):
        """Write one chromosome's base codes; a no-op if another run got there first."""
        from kackle.computation import n_runs, pack_codes

        os.makedirs(self.path, exist_ok=True)
        meta = os.path.join(self.path, "cache.json")
        if not os.path.exists(meta):
            fd, tmp = tempfile.mkstemp(dir=self.path, prefix=".cache.json.")
            with os.fdopen(fd, "w") as f:
                json.dump(self._meta, f, indent=1, sort_keys=True)
            os.replace(tmp, meta)
        tmp = tempfile.mkdtemp(dir=self.path, prefix=".tmp-")
        try:
            np.save(os.path.join(tmp, "packed.npy"), pack_codes(codes))
            np.save(os.path.join(tmp, "runs.npy"), n_runs(codes))
            # "length" last: its presence marks the chromosome complete.
            with open(os.path.join(tmp, "length"), "w") as f:
                f.write(str(codes.shape[0]))
            try:
                os.rename(tmp, self._chrom_dir(chrom))
            except OSError:
                if not self.has(chrom):
                    raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
