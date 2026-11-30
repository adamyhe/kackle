# Roadmap

Known issues and planned work. Shipped changes go in
[CHANGELOG.md](CHANGELOG.md).

## Known issues

### Screening contamination from nearby spikes (handled only in `--adapter` mode)

The screen compares a site's artifact position with the mean of the rest of
its `[anchor - source, anchor + source)` neighborhood, so a spike at a nearby
candidate inflates that background and can hide a real artifact.
`test_correct_kmers_conserves_cluster_totals_under_parallel_dense_overlaps`
shows it on planted spikes.

On the 6 PRO-seq samples (hg38, TGG pass, 1.9–2.8M sites flagged per sample),
the candidate fixes would add:

| fix | extra flags | notes |
|---|---|---|
| mean excluding other candidates' artifact bases | +2.0–2.6% | drops non-spike candidates from the background too |
| re-screen the corrected signal | +1.2–1.6% | 5% of additions are resampled draws flagged again |
| re-screen: original value vs neighborhood with flagged target windows left out | +1.4–1.9% | deterministic |
| median background | +15% (TGG), +100% (TGGAA) | the median is usually 0 in sparse PRO-seq |

The added sites are weak (71–78% have 1–2 reads). The deterministic re-screen
was implemented and validated (exactly equal to 0.2.0 when off; nothing
changed outside motif windows; chunking still exact), but it made per-motif
metaplots worse. The artifact-base / flank ratio fell in every sample, on
both strands and motifs: TGG 0.92–1.06 → 0.89–1.00 (mean 0.99 → 0.94),
TGGAA:1 0.82–0.92 → 0.80–0.88. It also removed 0.2–0.45% more of the
total signal. Replacing extra 1–2-read bases with flank-level values pulls
the average below the flank. It also doesn't make the TGGAA:1 pass
unnecessary: with the TGG pass alone, TGGAA:1 sites stay at 1.5–2.0× their
flanks either way. So the contamination is real but small, and fixing it
this way costs more than it gains. Revisit only together with the
low-count issue below, which is likewise handled only in `--adapter` mode.

`--adapter` uses a version of the same deterministic re-screen (leave
stage-1-flagged artifact bases out of the background), and there it barely
moved the result: TGG 0.90–1.03 against 0.91–1.05 for two-pass base mode.
So the contamination is handled in adapter mode, with base-only replacement
and adapter-defined sites; motif passes still screen once.

### Single reads on an empty background (handled only in `--adapter` mode)

A site is flagged when its artifact base exceeds `threshold` times the
neighborhood mean, so with no other reads within ±`source`, one read is
enough (1 > 10 × 0). On the 6 samples, 36–41% of flagged TGG sites have a
single read at the artifact base, and in base mode such a read is always
removed.

How many of those reads are artifacts depends on the adapter match class.
Against all positions on an empty background, about 70% of lone reads are
artifacts at bare TGG, 91% at TGGA, 95% at TGGAA, but only 23–26% at
5–7-base matches with a mismatch inside TGG (`kackle_realdata/results/lowcount`;
AGG/CGG/GGG controls understate these shares, since they are one-mismatch
TGG look-alikes themselves). So a global minimum is wrong, and a class-aware
one fits.

Since #16, `--adapter` requires 2 reads at sites that qualify for no tier
(`--adapter-base-min-reads`, default 2), which with the default tiers are
the short 1-mismatch matches; bare TGG has its own `3/0` tier at `-r` and
keeps a minimum of 1. On the 6 samples (artifact base / flank,
`results/lowcount_validate2`):

| class | 0.3.0 | now |
|---|---|---|
| exact TGG | 0.73–0.84 | 0.73–0.84 |
| exact TGGA | 1.08–1.28 | 0.97–1.15 |
| exact TGGAA | 1.26–1.35 | 1.19–1.25 |
| 1 mismatch in TGG, 5–7 bases | 0.45–0.50 | 0.80–0.90 |

(TGGA/TGGAA moved because of the tier-assignment fix in the same PR.) Also
tried and rejected: a 2-read minimum at bare TGG too (leaves its artifact
in: 1.26–1.63), and dropping the short 1-mismatch class as candidates
(`--adapter-min-match 3,8`: 1.59–1.91, above every exact class).

Motif passes (`-k`/`-b`) still flag single reads; `--min-reads N` (default
1) is there if a minimum is wanted.

### `--resample window`: resampled total isn't density-preserving when `source != 2 * target`

Each flagged span is redrawn with a total equal to its flank sum, scaled by
`span_width / (2 * target)`. Isolated sites have `2 * (source - target)` flank
bases and `2 * target` target bases, so the per-base level is only preserved
when `source = 2 * target`, as with the defaults (10 and 5). With `-s 20 -t 5`,
for example, a corrected window gets three times the local density. Base
mode, the default since 0.3.0, doesn't use `target`, so this only matters for
`--resample window`. Scaling by `span_width / flank_width` instead would fix
it, but would change window-mode output for every non-default
`source`/`target` setting.

## Experimental: `--adapter` mode

The artifact is primer mispriming on 3' adapter look-alikes inside real
fragments. Reads end at the base just before a stretch of genome that
resembles the adapter's 5' end (`TGGAATTCTCGG` for the TruSeq small-RNA
adapter). On the 6 samples, the raw spike grows with how much of the adapter
matches:

| match | raw spike |
|---|---|
| TGG, then off-adapter | 3.3× |
| TGGA | 14× |
| TGGAA | 73× |
| TGGAAT | 232× |
| 8–12 adapter bases | 560–1350× |

A mismatch inside TGG is tolerated when the rest matches: one mismatch at the
T followed by 7 more adapter bases gives 40×. Of the 16 TGGAA:1 variants, four
(TCGAA, GGGAA, TGGTA, TGGCA) carry almost no artifact. After the TGG pass,
most of what remains is below the 10× threshold: TGGA–TGGAATT sites sit at
1.6–2.4× their flanks with only about 0.15% flagged.

Corrected TGGAA:1 sites sit below their flanks (0.80–0.92) because 57% of
them have no TGG at the anchor (the mismatch is in the first three bases),
and those already sit at 0.30–0.37 of the flank in the input.

Experimental since 0.3.0 (#14); usage in the README.

- A position is a candidate when the RNA-sense sequence that follows matches
  the adapter's 5' end: at least 3 bases with no mismatches, or 5 with one.
- Tiers lower the fold threshold for stronger matches, by match length and
  optionally mismatch count, with an optional minimum read count
  (`LEN[/MAXMM][:FOLD[:MINREADS]]`, default `3/0,4/0:7,8:5,10:3`).
- One pass, in two stages: a plain screen, then a rescreen whose background
  also leaves out the artifact bases flagged in the first stage. A first
  version left every candidate's artifact base out of the background; that
  flagged more weak sites and pulled the corrected level down by about 0.05.
- `-k` / `-b` multi-pass stay for other artifact types.

On the 6 samples, ratio = artifact base / mean at 20–50 bp from the motif:

| | two-pass base (TGG:0 → TGGAA:1) | two-stage, `8:5,10:3` | two-stage, 0.3.0 default `4/0:7,8:5,10:3` |
|---|---|---|---|
| TGG metaplot | 0.91–1.05 | 0.90–1.03 | 0.83–0.94 |
| TGGAA metaplot | 0.80–0.89 | 0.81–0.90 | 0.72–0.81 |
| exact TGG (3 bases) | 0.82 | 0.78 | 0.78 |
| exact TGGA / TGGAA | 1.53 / 1.58 | 1.56 / 1.68 | 1.19 / 1.30 |
| 1-mismatch, 8–10 bases | 0.65–1.29 | 0.32–0.58 | 0.32–0.58 |
| 1-mismatch 5–7 bases, non-TGG 5-mers | 0.32–0.67 | 0.32–0.66 | 0.32–0.66 |
| signal removed | 22.30–35.14% | +0.02–0.05 points | +0.13–0.15 points |
| time per sample | 1:35–1:54 | | 15–60 s |

The exact-match tier changes only the classes it targets; every other class
is the same to two decimals. A plain `4:7` length tier, by contrast, also
lowered the threshold for one-mismatch 5–7-base matches, which carry almost
no artifact, and pulled them down to 0.22–0.43.

**The metaplot ratio is not a good target on its own.** The TGG metaplot
pools exact TGG-only sites, which sit naturally at about 0.78, with TGGA+
sites that still carried leftover artifact. Its "about 1.0" after two-pass
correction was partly that leftover cancelling a natural dip. Judge changes
by match class instead. `4/0:5` goes further (exact TGGA 1.00, TGGAA 1.14;
TGG metaplot 0.79–0.90); without an artifact-free library we can't tell
whether that over-corrects, so the default stops at 7×.

Open:

- About 36k artifact reads per sample remain at exact TGGA/TGGAA sites. Some
  of it is probably spread over many sites only a few times above
  background, which no per-site threshold can remove cleanly.
- Calibrate the tiers per library from the input itself, and report artifact
  signal by match class.
- The artifact base sits just before the look-alike in RNA orientation,
  which holds for 3'-end tracks like these. Other library layouts would need
  an option for which side the adapter is on.
- **UMI adapters are untested on real data.** Leading `N`s are now skipped
  (they don't count toward match length) and the artifact base is taken as
  the base before the UMI, which assumes the UMI is trimmed from reads. That
  geometry needs checking on a UMI library.
- **Making `--adapter` the default.** It has been validated on one dataset
  (6 samples, one lab, the TruSeq small-RNA adapter), and its tiers were
  tuned on those samples. It needs a second dataset, ideally another
  protocol or adapter, where it beats `--resample base` with TGG → TGGAA:1 by
  the per-class measures (a UMI library would also check the `N` handling). It would also make the
  default depend on the input mode, since BED6 (`-b`) users can't use it.

## Performance

Profiled on hg38 (PROseq_2, one 16-core node; `kackle_realdata/results/floor`
and `results/matcher`, timeline harness `scripts/floor_timing.py`). The 0.3.0
"floor" of about 17 s at `-w 16` was not fixed costs: start-up, chunk
planning and writing together take about 3.5 s, and 82% of worker time
(169 of 205 CPU-s) was site location. Since the faster matchers (Unreleased),
a default run takes 7.7 s and about 100 CPU-s, `--adapter` 9.9 s and 136
CPU-s. Worker time is now location 25, correction kernels 30, reads 8, and
sparsifying and dtype conversion 11 CPU-s.

For many samples (e.g. reprocessing a large collection):

- **Keep the numba cache between jobs.** With an empty cache every worker
  compiles the kernels itself (about 8 s each), which cost 41 s of wall time
  and about 155 CPU-s per run. Point `NUMBA_CACHE_DIR` at one persistent
  directory (or install kackle where its `__pycache__` is writable).
- **Run several samples per node.** Four samples at once with `-w 4` each
  took 23 s, about 6 s per sample and 87 CPU-s each, against 7.7 s per sample
  one at a time at `-w 16`. CPU per sample, not wall time per run, is the
  cost that adds up.
- **Share a site cache** (`--site-cache DIR` or `KACKLE_SITE_CACHE`). In
  paired runs on one node it took a sample from 140 to 109 CPU-s (4 at once,
  `-w 4`), and from 8.2 to 6.4 s per sample with 16 runs at once at `-w 1`.
  Wall times vary by about 40% between jobs on shared nodes, so compare
  within one job.

Remaining, roughly in order of payoff:

1. ~~**Locate sites once per genome.**~~ Done: `--site-cache` (Unreleased).
2. **Dense float64 reads.** Each chunk's strand is read as a dense float64
   array and converted to int32 (about 120 MB per 10 Mb chunk). Reading as
   int32 directly, or reading covered intervals, would cut the per-worker
   peak.
3. **BED6 mode reads `chrom`/`name` with the pandas `string` dtype.** The BED
   is now grouped once (`bed_anchor_index`); reading `chrom` as a category
   would also shrink the loaded table.
4. **`kackle-metaplot`:**
   - **A numba kernel for the sparse sum.** `chrom_window_sums` does
     `2 * flank + 1` NumPy gathers over each track's nonzero bases; a fused
     loop would be faster.
   - **Read covered intervals instead of dense chromosomes.** Each track is
     read as a dense float array (about 80 MB per 10 Mb chunk), but PRO-seq covers
     only a few percent of bases. Depends on whether figwig can return
     intervals (not yet checked).
   - Caching sites across invocations is no longer worth it: locating all
     hg38 sites takes about 40 CPU-seconds.

**Plot features** (not performance): overlay several "after" tracks in one
figure, and show each motif spec separately instead of pooling them.

## Evaluating changes

Findings that any change to screening or resampling should be checked
against (ratio = signal / mean at 20–50 bp from the motif):

- **Judge by adapter match class, not the pooled metaplot** (see the
  `--adapter` section): the TGG metaplot mixes sites that are naturally below
  their flank with sites that still carry artifact.
- **The dips at the motif's own G bases are real.** In raw input, AGG, CGG
  and GGG show the same low signal at their G bases (0.2–0.6) with no spike
  at the base before the motif (0.8–1.4×, against 11–17× at TGG). A
  correction should keep them: at TGG offset +1 (plus strand) the input is
  0.13, base mode 0.18, and window mode, which fills them in, 0.33.
- **Not every rise is flattening.** The input's dip at TGG offsets −5 to −2
  (about 0.75) rises to about 1.0 in every mode, including base mode,
  because correction removes other TGG sites' spikes from the flank used for
  normalization.
- Control motifs still spike where they overlap TGG sites: GGG preceded by T
  (2–3× at −2), and AAA after TGG, which makes TGGAA (about 2× at −4).

## Open questions

### Peak on the C of CGG

In raw input (PROseq_2 and PROseq_7), the C of CGG sits at about 3× its
20–50 bp flank on the plus strand, while AGG and GGG show nothing at the
same position. It isn't a TGG overlap. It may be biology at CpGs rather
than this artifact; not yet checked.
