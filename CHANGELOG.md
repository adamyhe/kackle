# Changelog

Notable changes to kackle. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/) (pre-1.0, so minor versions may
change behavior). Planned work and known issues live in [ROADMAP.md](ROADMAP.md).

## [Unreleased]

## [0.5.0] - 2026-12-28

Adds `kackle-scan` for identifying mispriming adapters from bigWig tracks,
and switches `--adapter` mode to per-library empirically calibrated tiers
(`--adapter-tiers auto`, now the default). Motif-pass (`-k` / `-b`) output
is unchanged from 0.4.0; `--adapter` output changes under the default
`--adapter-tiers auto` (pass `--adapter-tiers 3/0,4/0:7,8:5,10:3` to restore
the 0.4.0 fixed tiers).

### Added

- `kackle-scan` (experimental) checks a track for mispriming artifacts and names the likely
  adapter, for data whose adapter isn't known. It ranks every 5-mer by enrichment at the base
  just before it, at offsets −8 to +8. It also scores a bundled list of candidate adapters by
  enrichment against match length: fastp's known adapters plus the nascent-RNA protocols' 3′
  adapters, with UMI variants. Extra candidates come from `-a FILE` or `--candidate SEQ`.
  Outputs are k-mer and candidate tables, the raw sums, and a report with a heuristic call.
  It also draws metaplots of signal around the top candidates' sites, one line per match
  length (`--metaplots N`, default 3).
  Only the nonzero signal bases are visited. The optional `--genome-cache DIR` keeps the
  genome 2-bit packed (`GenomeCache` in `kackle.site_cache`, about 0.75 GB for hg38) so later
  runs skip parsing the FASTA. A whole-genome hg38 scan takes about 30 s on 16 threads at
  about 2 GB, or about 19 s with a warm cache.
- `kackle-scan` robust statistics against hot loci, sequence context, and homopolymer tracts.
  Each site's artifact-base value and background mean are capped at a quantile of the track's
  nonzero per-base values and background means (`--cap-quantile`, default 0.999, from one
  extra read of the bigWigs; `0` = no cap). Capped sums are the raw sums minus what capping
  takes off, which only the bases and positions above the cap contribute, so they need no
  per-site storage. A Poisson bootstrap over sites matching ≥ 8 bases (`--bootstrap N`,
  default 200, `--bootstrap-seed`) gives the capped ratio's 95% interval. New columns, after
  the old ones: capped ratios by match length, `capped_ge5`/`capped_ge8`, the capped 5′ k-mer
  ratio and z, `rise` (capped ≥ 8 over capped 3 bases), `ci_lo_ge8`/`ci_hi_ge8` and
  `call_check`; the k-mer table gets the capped ratio and z at the artifact base.
  The call now also needs, at ≥ 8 matching bases, a capped ratio ≥ 5 (`--min-capped-ratio`),
  a bootstrap lower bound ≥ 3 (`--min-ci-lower`), a rise ≥ 3 (`--min-rise`), and—for
  candidates starting with a ≥ 5-bp homopolymer (`HOMOPOLYMER_PREFIX_MIN`)—enrichment that
  holds up and rises ≥ 1.5× past the homopolymer (`L ≥ H + 1`, fixing #31 where genomic
  poly-A/T tracts triggered `FlowCell1`/`FlowCell2` false positives while still retaining
  genuine oligo(dT)-fused RT primers). It takes the best-ranked candidate that passes rather
  than only the top one, and reports why each listed candidate is or isn't called
  (`hot locus`, `flat across lengths`, `homopolymer prefix`, ...).
- **Per-library empirical tier calibration for `--adapter` (`--adapter-tiers auto`, now the
  default)**: `calibrate_adapter()` (`kackle.adapter`, backed by `adapter_class_ids` /
  `adapter_class_sums` in `kackle.computation`) measures per-site-capped artifact/flank
  enrichment across 10 mutually exclusive match classes (`3/0`, `4/0`, `5/0`, `6/0`, `7/0`,
  `8-9/0`, `10+/0`, `5-7/1`, `8-9/1`, `10+/1`) directly from the input bigWigs before
  correction and derives per-class `(fold, min_reads)` rules (`calibrate_tiers_from_enrichment`,
  `CalibrationResult.format_report()` with `-v`):
  - Classes below 1.5× capped enrichment (or without a 3σ excess over at least 10 expected
    background counts) are skipped altogether (`base_threshold = inf`), so clean tracks pass
    through untouched and mild libraries stop over-correcting short exact/1-mismatch classes.
  - Rare long matches (`L ≥ 8`) use `min_reads = 1` starting at ≥ 10× enrichment (fold 6× for
    10–30×, 4× for 30–100×, 3× for ≥ 100×); shorter/medium classes (`L ≤ 7`, `5–7/1`) always
    keep `min_reads ≥ 2` so sparse gene-body single reads are preserved.
  - Streams bigWigs in 16 Mb chunks (`CALIBRATION_CHUNK_SIZE`) and reuses `--site-cache`,
    keeping peak RSS at 1.15–2.12 GB on hg38/mm10 (within 0.26–0.42 GB of 0.4.0); clean tracks
    finish ~15% faster than 0.4.0 because screening is skipped.

### Changed

- `--adapter-tiers` now defaults to `auto` instead of `3/0,4/0:7,8:5,10:3`. Pass explicit
  tiers (e.g. `--adapter-tiers 3/0,4/0:7,8:5,10:3`) to use fixed thresholds.

### Fixed

- `tests/test_site_cache.py`: bump file mtime when mutating a copied FASTA in place so coarse
  Linux filesystem timestamps don't hit the stat memo.

## [0.4.0] - 2026-12-06

Output differs from 0.3.0 in value, not in distribution: random draws are now
keyed by seed and position (`--seed N` makes runs reproducible), so outputs
don't match 0.3.0 draw for draw. `--adapter` output also changes (a tier
matching fix, and 2 reads required at sites in no tier), as does
`--resample window` with non-default `-s`/`-t`. Runs are faster and use less
memory throughout, most of all in BED6 mode, and the CLIs no longer
import pandas.

### Added

- `--min-reads N` (`min_reads=` in `correct_bigwigs` and `kmer_resample`):
  a site is flagged only if its artifact base also has at least `N` reads.
  The default, 1, leaves output unchanged. With an empty neighborhood a
  single read passes any fold threshold; `--min-reads 2` keeps those reads.
- `--adapter-tiers LEN[/MAXMM]:FOLD[:MINREADS]`: a tier can set its own
  minimum artifact-base count. Tiers without one, and sites that qualify for
  no tier, use `--min-reads`. `AdapterSiteProvider` tiers become 4-tuples
  (3-tuples are still accepted) and gain `pass_min_reads`.
- `--adapter` handles leading `N`s (a UMI, as in `NNNNNNTGGAATTCTCGG`):
  they stay in the look-alike window, so the artifact base is the base before
  the UMI, but are not compared and don't count toward match lengths. Before,
  `N` matched every base and nearly every position became a candidate.
- `--seed N` (`seed=` in `correct_bigwigs` and `kmer_resample`): the same
  seed and inputs give the same output, whatever `-w`, `--chunk-size` or
  `--worker-backend`. Before, the draws came from numba's per-thread
  generator and couldn't be seeded, so every run differed. Each draw is now a
  function of the seed, chromosome, strand, motif pass and position, from a
  counter-based generator: Poisson draws by inversion (mean below 10) or
  NumPy's PTRS rejection sampler, and window-mode Dirichlet-multinomial draws
  (all concentrations 1) as uniform random compositions. Without `--seed` a
  fresh seed is drawn and printed with `-v`. The draws have the same
  distributions as before, but differ in value, so outputs aren't
  comparable draw for draw with earlier releases. `kmer_resample` with the
  same seed reproduces that strand of `correct_bigwigs`.
- `--site-cache DIR` (default `$KACKLE_SITE_CACHE`; `site_cache_dir=` in
  `FastaMotifSiteProvider` and `AdapterSiteProvider`): located sites are
  stored once per genome and site settings and read back in later runs. On
  hg38 (4 PRO-seq samples at once, `-w 4`) a sample took 28.5 s instead of
  36.4 s and 109 CPU-s instead of 140; location in the workers fell from 33 to
  3 CPU-s (53 to 11 in `--adapter` mode). Entries are keyed by a hash of
  the FASTA's contents, so copies of a FASTA share one; adapter entries hold
  match lengths, not tiers, so `--adapter-tiers` and thresholds can change.
  Sites read back from the cache were identical to located ones on every
  hg38 main chromosome (motif, adapter and UMI-adapter mode). An entry is
  about 0.9 GB (motifs) or 1 GB (adapter) for hg38.

### Changed

- **`--adapter` needs 2 reads at sites that qualify for no tier**
  (`--adapter-base-min-reads`, default 2; `base_min_reads=` in
  `AdapterSiteProvider`). With the default tiers these are 5–7-base matches
  with a mismatch inside TGG, whose single reads are mostly natural signal.
  Bare exact TGG gets its own tier, `3/0`, at `-r`, so it keeps a minimum of
  1; the default tiers are now `3/0,4/0:7,8:5,10:3`. A tier's FOLD may be
  left out to use `-r`. On 6 PRO-seq samples this raised the corrected
  1-mismatch 5–7-base class from 0.45–0.50 to 0.80–0.90 of its flank, left
  every other class unchanged, and removed about 0.26 points less signal.

- **Site location is 6.6× faster in motif mode and 3.6× in `--adapter`
  mode**, with the same sites. On hg38 (PROseq_2, 16 cores, warm numba cache)
  a default run takes 7.7 s instead of 16.8 s and about 100 CPU-s instead of
  237; `--adapter` 9.9 s instead of 18.2 s (136 CPU-s instead of 263).
  Location was 82% of worker time. The motif matcher
  (`motif_window_mask`) now scans precomputed base codes one motif column at a
  time, which vectorizes, instead of checking each window in turn; the
  adapter matcher (`adapter_candidates`) rejects most windows with a
  vectorized check on the first bases, matches the minus strand in place
  instead of reverse-complementing the sequence, and returns only
  candidates. Each thread keeps one open FASTA handle (`thread_fasta`)
  instead of reopening the index for every chunk. Motifs longer than 127
  bases are no longer supported by the numba matcher.

- **`--resample window` keeps the local level for any `-s`/`-t`.** A
  flagged span's total was its flank sum scaled by `span_width / (2 *
  target)`, which keeps the flanks' per-base level only when `source = 2 *
  target`; with `-s 20 -t 5` a corrected window got three times the local
  level. It is now scaled by `span_width / (2 * (source - target))`. Output
  is unchanged at the defaults (10 and 5) and in base mode, the default.

- **`kackle-metaplot` sums are a fused numba kernel** (`track_window_sums`):
  one parallel pass over each track's covered bases instead of `2 * flank +
  1` NumPy gathers, also skipping non-finite values and taking absolute
  values in the same pass. On hg38 (PROseq_2) a `-w 1` run took 37 s instead
  of 77 s, with byte-identical output tables.
- **BED6 mode is about 5× faster and uses a fifth of the memory.** BED6
  files are parsed in parallel with numba straight into anchor arrays
  (`kackle.bed6.read_bed6_anchors`) instead of into a six-column pandas
  table that was then grouped, and chunk planning sorts anchors instead of
  calling `np.unique`, which in NumPy 2.4 hashes first and took 62 s on a
  genome-wide TGG BED6 (107M rows) while the workers waited. Anchors keep
  file order, so outputs are unchanged. On hg38 (PROseq_2, that BED6,
  `-w 16`) `kackle -b` takes 20–25 s instead of 115 s, with the parent's
  peak at 1.3 GB instead of 7.3 GB; `kackle-metaplot -b` takes 22–29 s
  instead of 59 s (1.6–1.8 GB instead of 8.5 GB). The parse alone takes
  about 2.5 s. `.gz`, `.bz2` and `.xz` files are read on the fly, lines may
  have more than six columns, and a malformed line is named with its byte
  offset. Library callers passing `motif_beds` tables still go through
  pandas, now with categorical `chrom`, `name` and `strand` columns
  (`read_bed6`).
- **pandas is imported only by the DataFrame APIs** (`read_bed6`,
  `kmer_resample`, `bed_from_starts`, `locate_motif*`,
  `motif_beds_from_fasta`), not by the CLIs or their spawned workers, which
  each spent about 0.17 s importing it (`import kackle.correction`: 0.36 s
  instead of 0.53 s). `--out-bed6-prefix` writes its rows with a numba
  formatter instead of `DataFrame.to_csv`, with byte-identical files: with
  `-k TGG:0` on hg38 (107M rows) a run took 13–17 s instead of 170 s.
  `read_chrom_sizes` parses the file directly and names a malformed line.
- **Workers convert reads to counts in place** (`float_to_counts`): the
  float32 read buffer becomes the int32 counts, instead of a second array
  from `astype`. A default hg38 run at `-w 16` took 15.6–16.2 s instead of
  17.0–17.8 s in the same job, and 29 s instead of 32 s at `-w 1`.
- **Less memory for deep data**: `kackle` writes each chunk to the output
  bigWigs as soon as it and every chunk before it are done, instead of holding
  a chromosome's chunks and concatenating them, and passes float32 values
  to the writer without widening them to float64. Output is unchanged. With
  `-w 16` on hg38, the parent's peak memory fell from 0.74 to 0.62 GB on a
  PRO-seq sample, 1.13 to 0.84 GB on 6 samples summed, and 7.15 to 3.16 GB
  on synthetic signal covering 30% of bases, with the same run time.

### Fixed

- `scripts/compare_versions/run_version.py` failed on releases since
  `--min-reads`, which pass `correct_kmers` more arguments than its wrapper
  took. Exact mode now also passes `--seed` to releases that have it.
- `-w`/`--chrom-workers` (and `auto`) was capped at the number of
  chromosomes, not chunks, so a run over one chromosome used no workers
  even when `--chunk-size` split it (chr1 alone: 25 chunks, run serially).
  Workers are now capped at the number of chunks, in `kackle`,
  `kackle-metaplot` and `correct_bigwigs`.
- `--adapter` tiers with a mismatch limit (such as the default `4/0:7`)
  missed sites whose exact prefix was followed by a mismatch and more
  matching bases: TGGA·T… counted as a 6-base match with one mismatch, failed
  `4/0` and fell to the base threshold. About a quarter of exact TGGA/TGGAA
  sites were affected. A site now qualifies when any prefix of at least the
  tier's length has at most its mismatches. `adapter_match_lengths` returns
  the longest match for each mismatch budget. This changes default
  `--adapter` output.
- The default thread budget (`-w auto`, `--numba-threads auto`, writer
  threads) came from `os.cpu_count()`, which on a Slurm node counts the whole
  machine; without `NUMBA_NUM_THREADS` set, numba then refused the thread
  count and the run failed. It now uses the CPUs the process may run on,
  capped at numba's limit.

## [0.3.0] - 2026-11-18

Output differs from 0.2.0: base-only resampling is now the default, and
nearby flagged sites are no longer corrupted by parallel races. Pass
`--resample window` for 0.2.0-style window resampling.

### Added

- Support for Python 3.14. No compiled bigWig or FASTA dependencies remain
  ([#4](https://github.com/adamyhe/kackle/pull/4)).
- `figwig[fast]` extra, which adds the libdeflate compressor for bigWig
  writing ([#4](https://github.com/adamyhe/kackle/pull/4)).
- `kackle-metaplot -w/--chrom-workers` and `--worker-backend`, and a
  `PREFIX.tsv` of the plotted values next to the PNGs.
- **`--resample {base,window}`** (`resample=` in `correct_bigwigs` and
  `kmer_resample`). `base`, now the default, replaces only a flagged site's
  artifact base, with a Poisson draw from the mean of its neighborhood
  without the other flagged artifact bases. `window` redraws the whole
  target window as in 0.2.0
  ([#14](https://github.com/adamyhe/kackle/pull/14)).
- **`--adapter SEQ`** (experimental, FASTA mode): derive candidate sites from
  the 3' adapter sequence instead of fixed motif passes, and screen them all
  in one pass with base-only resampling. Candidates match the adapter's 5'
  end (`--adapter-min-match`, default `3,5`). Stronger matches get lower
  thresholds (`--adapter-tiers LEN[/MAXMM]:FOLD`, default `4/0:7,8:5,10:3`).
  The screen rescreens each site without the artifact bases flagged in a
  first, plain stage, so it is order-independent. On 6 PRO-seq samples it
  matched the two-pass `TGG:0` → `TGGAA:1` base-mode correction in one pass
  (about 15–60 s per sample instead of 1:35–1:54), and it removed about 60% of
  the artifact left at exact TGGA/TGGAA sites without changing other site
  classes ([#14](https://github.com/adamyhe/kackle/pull/14)).

### Changed

- **Base-only resampling is the default** (`--resample base`). 0.2.0 redrew
  the whole ±`target` window of a flagged site from its flanks, which also
  filled in real dips at the motif's G bases (TGG offset +1: input 0.13 of
  the 20–50 bp flank, window mode 0.33, base only 0.18). Base mode changes
  only artifact bases. On 6 PRO-seq samples the corrected artifact base sat
  at 0.91–1.05 of its flank at TGG sites (window mode 0.92–1.06) and
  0.80–0.89 at TGGAA:1 sites (0.82–0.92); it removed about 1% more of the
  total signal, mostly reads that window mode had put back into the dips.
  `--resample window` keeps the old behavior. `-t/--target` only matters in
  window mode.
- **Large chromosomes are split across workers** (`--chunk-size`, default
  10 Mb, in `kackle` and `kackle-metaplot`; `0` turns it off). `kackle` cuts
  only where no anchor of any motif pass or strand lies within
  `max(source, target)` bases, so chunks never interact and the output is the
  same as for whole chromosomes. Each chunk locates its own sites and reads
  only its own signal. On hg38 (PROseq_2), peak memory per process fell from
  2.1–4.2 GB to about 0.8 GB for `kackle`, and from 1.8 to 0.23 GB for
  `kackle-metaplot`, whose 16-worker run now takes 25 s instead of 51.
  `FastaMotifSiteProvider` gains `starts_for_region`.
- **`kackle` corrects both strands in one pass and streams the output.** Each
  chromosome task locates its motif sites for both strands once, then
  corrects plus and minus in turn, and each finished chromosome is written to
  both bigWigs as soon as the chromosomes before it are done. There is no
  longer a genome-wide per-base DataFrame per strand, nor a second worker pool
  for the minus strand. BED6 mode groups the BED once instead of re-filtering
  it for every chromosome. Output is unchanged. The new `correct_bigwigs`
  function is the CLI's pipeline; `kmer_resample` (one strand, returns a
  DataFrame) is unchanged for library callers. On hg38 with 4 workers, a
  run fell from 38.6 to 29.9 s and its peak from 3.4 to 2.1 GB.
- **Motif location returns start arrays and uses a numba kernel.**
  `FastaMotifSiteProvider.starts_for_chrom` and the new `locate_motif_starts`
  return sorted per-strand start arrays from a numba Hamming-distance kernel,
  instead of building a sorted pandas BED6 table for every motif. `kackle`
  locates only the strand each pass corrects. BED6 tables are built only for
  `--out-bed6-prefix` and the `locate_motif*` / `for_chrom` helpers, with the
  same contents as before. Sites are identical to 0.2.0. On hg38, locating
  all sites fell from 22 minutes and 9.1 GB to 39 s and 0.8 GB; a `kackle`
  run with 4 workers from 40 to 4 minutes (37.7 to 10.4 GB peak), and a
  whole-genome `kackle-metaplot` from 5 minutes to 1 with 8 workers (6.9 to
  1.8 GB per worker).
  `--motif-match-backend` now takes `auto` (default: numba, or `python`
  when numba JIT is disabled), `numba` or `python`.
- **`kackle-metaplot` runs at genome scale.** It now works one chromosome at
  a time: sites are located per chromosome (in parallel), each track is read
  densely once, and the profile is summed over the track's nonzero bases
  instead of reading a 101-base window per site. No genome-wide site table is
  built. Output is unchanged (matches the windowed implementation to
  floating-point rounding). A whole-genome hg38 plot (about 115M sites per
  strand, pooled over both motifs) takes about 8 minutes with 4 workers or 5
  with 8, with about 7 GB peak per worker. 0.2.0 took 40–60 minutes.
- **Lower `kackle-metaplot` memory per worker.** Motif tables are dropped as
  soon as the start arrays are extracted, tracks are read, summed and freed
  one at a time, and the per-base site-count vector is uint8 instead of
  int32. On hg38, peak RSS per worker fell from 11.2 GB to 6.9 GB (34.8 GB
  for the whole run at `-w 8`), with byte-identical output.
- **bigWig I/O uses figwig instead of pybigtools**
  ([#4](https://github.com/adamyhe/kackle/pull/4)). figwig's reader threads are
  capped at the per-worker numba thread count. `write_bigwig` writes one chromosome at a
  time. Corrected output is unchanged: on 6 real PRO-seq samples it matched
  0.2.0 within resampling noise.
- **FASTA access uses pyfaidx instead of pyfastx**
  ([#4](https://github.com/adamyhe/kackle/pull/4)). Chromosome names come
  from the `.fai` index, which is built once in the parent process before
  chromosome workers start. FASTA input must be uncompressed or
  bgzip-compressed (plain gzip isn't supported), and pyfaidx writes a `.fai`
  next to the FASTA on first use.
- **Nearby flagged sites are now corrected together** in window mode
  (`correct_kmers`).
  Flagged anchors closer than `source + target` are merged into a cluster, and
  each cluster's `[first - target, last + target)` span is redrawn once from
  the flanks just outside it. The redrawn total is the flank sum scaled by
  `span_width / (2 * target)`. Isolated sites are unchanged. Outputs differ
  from 0.2.0 only where flagged sites are close together. On 6 real PRO-seq
  samples, clustered-window totals fell 0.8–1.5% and genome-wide signal fell
  0.16–0.30 percentage points relative to 0.2.0.

### Removed

- `--fasta-backend` on `kackle` and `kackle-metaplot`, the hand-rolled FASTA
  parser, and the `fasta_backend` argument of `FastaMotifSiteProvider`
  ([#4](https://github.com/adamyhe/kackle/pull/4)). Passing
  `--fasta-backend` is now an argparse error. The `python` motif-match
  backend is kept as a reference implementation.
- The ahocorasick-rs dependency. `--motif-match-backend ahocorasick` (and
  `match_backend="ahocorasick"`) still work as a deprecated alias for `auto`.

### Fixed

- `kackle-metaplot` reads motif windows in batches of 100,000 sites instead
  of all at once, so memory no longer grows with the site count (genome-wide
  hg38 TGG sites would have needed about 80 GB per array)
  ([#4](https://github.com/adamyhe/kackle/pull/4)).
- `--worker-backend thread` no longer crashes on a FASTA without an index.
  Under pyfastx, chromosome workers raced to build the `.fxi`; the pyfaidx
  `.fai` is built once before workers start
  ([#4](https://github.com/adamyhe/kackle/pull/4)).
- Overlapping target windows of flagged sites less than `2 * target` apart no
  longer race under parallel execution. Previously the last writer won, so
  output was non-deterministic and depth wasn't conserved.
- A neighboring site's spike inside a flagged site's flank no longer leaks
  into that site's redrawn total.

## [0.2.0] - 2026-07-31

### Added

- `kackle-metaplot`: before/after metaplots centered on motif starts.
- Cross-chromosome parallelism (`-w/--chrom-workers`, `--worker-backend`)
  alongside numba threads (`--numba-threads`), sized to avoid oversubscription.
- `--out-bed6-prefix` to save generated FASTA-mode motif sites.
- Support for Python 3.10–3.13.

### Changed

- `correct_kmers` became a fused screen-and-resample kernel that writes back
  only the `target` window of each flagged site instead of the whole `source`
  window. This changes output wherever flagged sites are within `2 * source`
  of each other: 0.1.0 could overwrite a neighbor's correction with original
  flank values, sometimes putting a spike back.
- The CLI moved from `kackle.cli` to `kackle.correction` (`run_correction`).

### Fixed

- Chromosomes missing from any input are skipped instead of crashing.
- Plotting bug in metaplot generation.

## [0.1.0] - 2026-07-09

### Added

- First packaged release: the `kackle` CLI for BED6 and FASTA modes,
  sequential motif passes (`TGG:0` then `TGGAA:1` by default), and numba
  correction kernels.

[Unreleased]: https://github.com/adamyhe/kackle/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/adamyhe/kackle/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/adamyhe/kackle/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/adamyhe/kackle/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/adamyhe/kackle/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/adamyhe/kackle/releases/tag/v0.1.0
