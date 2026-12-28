# kackle

[![PyPI](https://img.shields.io/pypi/v/kackle)](https://pypi.org/project/kackle/)
[![Tests](https://github.com/adamyhe/kackle/actions/workflows/ci.yml/badge.svg)](https://github.com/adamyhe/kackle/actions/workflows/ci.yml)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/kackle?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/kackle)

Kmer Artifact Correction (KACkle) -- A small python utility for eliminating k-mer artifacts caused by primer mismatching.

## Installation

Requires Python 3.10 or newer (tested on 3.10-3.14).

Install with `pip`:

```bash
pip install kackle
kackle --help
```

Or with `uv`:

```bash
uv tool install kackle
kackle --help
```

## Execution

Run with precomputed BED6 motif sites:

```bash
kackle -i plus.bw -I minus.bw -b sites.bed6 -o out.plus.bw -O out.minus.bw -c chrom.sizes
```

Or let kackle locate the original artifact motifs directly from FASTA. By default,
FASTA mode corrects exact `TGG` matches first, then `TGGAA` matches with up to one
mismatch:

```bash
kackle -i plus.bw -I minus.bw -f genome.fa -o out.plus.bw -O out.minus.bw -c chrom.sizes
```

FASTA mode locates motif sites one chromosome at a time to avoid materializing
whole-genome BED tables for common short motifs. It reads the FASTA through
`pyfaidx`, which writes a samtools-compatible `.fai` index next to the FASTA
on first use (uncompressed or bgzip-compressed FASTA only). Motifs are
matched with a numba kernel. A window matches `KMER:N` when every base is
A/C/G/T (any case) and at most `N` differ from the motif, so windows
containing `N` or IUPAC codes never match. `--motif-match-backend` selects
`numba` (the default, via `auto`) or `python`, a much slower reference (one
`str.find` pass per mismatch variant) that `auto` uses only when numba JIT is
disabled (`NUMBA_DISABLE_JIT=1`). Both return identical sites.

Custom motif order can be supplied with repeated `--motif KMER[:MISMATCHES]` flags.
To save the generated motif sites while using FASTA mode, add
`--out-bed6-prefix PREFIX`. This writes one BED6 file per motif pass, such as
`PREFIX.1.TGG.m0.bed6` and `PREFIX.2.TGGAA.m1.bed6`.

When correcting many samples of one genome, add `--site-cache DIR` (or set
`KACKLE_SITE_CACHE=DIR`) so sites are located once and read back in later
runs. On hg38 that cut wall and CPU time per sample by about a fifth (4
PRO-seq samples at once at `-w 4`: 36.4 s to 28.5 s). The first run locates
and stores every chromosome, which took about 10 s on 16 threads; later runs
read only their chunks' sites. Entries are keyed by a hash of the FASTA's contents (computed once per FASTA file, about 1 s
for hg38) and by the motif or adapter settings, so one directory can serve
several genomes and settings, and a copy of the FASTA (e.g. on node-local
scratch) uses the same entry. `--adapter-tiers` and the thresholds are
applied after loading, so changing them doesn't need new entries.
Concurrent runs, such as a Slurm array, can share a directory: each
chromosome is written under a temporary name and renamed into place. An
hg38 entry (main chromosomes) takes about 0.9 GB for the default motifs and
1 GB in adapter mode. Nothing removes old entries; delete the directory to clear it.

By default, kackle uses `--chrom-workers auto` to process multiple chromosomes
concurrently. Auto mode uses up to four chromosome workers, honors
`NUMBA_NUM_THREADS` as the total thread budget, and divides numba threads across
the chromosome workers. The CLI uses `--worker-backend process` by default so
FASTA matching, pandas filtering, and numba kernels can run in separate Python
interpreters. Set `--worker-backend thread` for lower process overhead, set
`--chrom-workers 1` for serial chromosome processing, or tune
`--numba-threads N` explicitly.

Chromosomes longer than `--chunk-size` (default 10 Mb) are split into chunks
that are corrected in parallel, so large chromosomes no longer bound the run.
Cuts are placed only where no motif site's window reaches across them, so the
output is the same as correcting whole chromosomes. `--chunk-size 0` turns
splitting off. On hg38, a run takes about 20–30 seconds with 4–16 workers and
under 1 GB per process.

A site is flagged when the signal at its artifact base (the base just before
the motif in RNA orientation) is more than `-r` (default 10) times the mean of
its neighborhood (`-s`, default 10 bp on each side). By default only that
base is replaced, with a Poisson draw from the neighborhood mean, so the
signal around the motif keeps its shape (`--resample base`). `--resample window` restores the
0.2.0 behavior: the whole window of `-t` (default 5) bp on each side is
redrawn from the flanks, which also fills in natural dips at the motif.

The draws are random. `--seed N` makes them reproducible: the same seed and
inputs give the same output files, whatever `--chrom-workers`,
`--chunk-size` or `--worker-backend`. Each draw is keyed by the seed, the
chromosome, the strand, the motif pass and the position. Without `--seed`
every run draws a fresh seed, which `-v` prints.

A site with no other reads in its neighborhood is flagged even when its
artifact base holds a single read. `--min-reads N` also requires at least `N`
reads at the artifact base (default 1, which adds nothing; it applies in
`--adapter` mode too). Whether single reads should be left alone is still
being evaluated (see the ROADMAP).

kackle processes chromosomes present in the intersection of `chrom.sizes`, both
input bigWigs, and the FASTA file when FASTA mode is used. Chromosomes absent
from any required source are skipped.

### Adapter look-alike sites (`--adapter`, experimental)

The TGG artifact comes from RT primer mispriming on stretches of real
fragments that resemble the 3' adapter: the read ends on the base just before
the look-alike, and the spike grows with how much of the adapter matches.
Instead of fixed motif passes, `--adapter` derives the sites from the
adapter sequence and screens them all in one pass:

```bash
kackle -i plus.bw -I minus.bw -f genome.fa -o out.plus.bw -O out.minus.bw -c chrom.sizes \
  --adapter TGGAATTCTCGG
```

- A position is a candidate when the RNA-sense sequence that follows matches
  the adapter's 5' end for at least 3 bases with no mismatches, or 5 with one
  (`--adapter-min-match 3,5`). The adapter may use IUPAC codes. Leading
  `N`s (a UMI at the start of the adapter, such as `NNNNNNTGGAATTCTCGG`) are
  part of the look-alike, so the artifact base is the base before them, but
  they aren't compared and don't count toward match lengths (in
  `--adapter-min-match` or `--adapter-tiers`). If your reads keep the UMI
  instead, pass the adapter without the `N`s.
- By default (`--adapter-tiers auto`), kackle measures per-site-capped
  artifact/flank enrichment directly from the input bigWigs across 10 match
  classes (`3/0`..`10+/0`, `5-7/1`, `8-9/1`, `10+/1`), skips any class below
  1.5× (so clean tracks pass through untouched and mildly affected tracks don't
  over-correct short classes), and assigns per-class fold thresholds and minimum
  read counts (`min_reads = 1` on rare `≥ 8`-bp matches at ≥ 10× enrichment,
  `min_reads ≥ 2` on shorter/medium classes). `-v` prints the calibrated tiers
  and per-class enrichments.
- Explicit fixed tiers can be passed instead
  (`--adapter-tiers LEN[/MAXMM][:FOLD[:MINREADS]]`, e.g. the 0.4.0 fixed tiers
  `3/0,4/0:7,8:5,10:3`): exact matches of 3 bases (bare TGG) at `-r`, of 4 or
  more at 7x, any match of 8 or more at 5x, 10 or more at 3x. Mismatched bases
  count toward the length, and a site takes the lowest fold it qualifies for.
  A tier without a FOLD uses `-r`; an optional `:MINREADS` gives a tier its
  own minimum artifact-base count instead of `--min-reads`. With explicit tiers,
  sites that qualify for no tier are flagged at `-r` and only with at least 2
  reads at the artifact base (`--adapter-base-min-reads`).
- The screen has two stages, both on the input: a plain screen, then a
  rescreen whose background also leaves out the artifact bases flagged in the
  first stage, so a nearby spike can't hide a site. The result doesn't depend
  on site order.
- As with motif passes, only the artifact base of a flagged site is replaced.

`--adapter` can't be combined with `-k`, `--out-bed6-prefix` or
`--resample window`. It assumes 3'-end tracks where the read end sits just
before the look-alike in RNA orientation.

### Finding the adapter (`kackle-scan`, experimental)

When you don't know a library's adapter, or whether it has mispriming artifacts at all,
`kackle-scan` checks the track for them and names the likely source:

```bash
kackle-scan -i plus.bw -I minus.bw -f genome.fa -c chrom.sizes -o sample
```

It measures two things, both as signal at a site's artifact base (the base just before it)
relative to the mean 20 to 50 bases away on both sides:

- **Every 5-mer** (`-k`), at offsets −8 to +8, with no candidate list needed. A mispriming
  adapter's 5′ 5-mer stands far out at offset −1. It's ranked by a robust z against all 5-mers.
- **Candidate adapters**, split by how many bases of each one the genome matches. The bundled
  candidates are fastp's known adapters and the 3′ adapters of the nascent-RNA protocols, each
  forward and reverse-complemented. Add more with `-a FILE` (`sequence<TAB>name`) or
  `--candidate SEQ[=NAME]`. Leading `N`s mark a junction UMI. A causal adapter's enrichment
  keeps rising with match length. A chance 5-mer hit falls away.

The report names the likely source if it passes a raw rule and three robust checks. Raw rule,
on sums pooled over all sites: its 5′ 5-mer has z ≥ 6, its enrichment is at least 5× at sites
matching ≥ 5 bases, and it doesn't fall from 5 to 8 bases. Robust checks, at sites matching
≥ 8 bases, with each site's artifact-base value and background mean capped at the 99.9th
percentile of the track's nonzero per-base values and background means:

- capped ratio ≥ 5 (`--min-capped-ratio`). One or a few very highly covered sites (snRNA or
  rRNA ends, say) can make a pooled ratio of hundreds that vanishes with capping (`hot locus`).
- lower end of its bootstrap 95% interval ≥ 3 (`--min-ci-lower`; `--bootstrap N` replicates,
  default 200, Poisson weights per site).
- rise ≥ 3 (`--min-rise`): capped ratio at ≥ 8 bases over capped ratio at exactly 3 bases.
  Mispriming is about 1× at 3 matching bases and climbs steeply with each one; enrichment
  that's the same 3–4× at every length is sequence context (`flat across lengths`).
- homopolymer prefix check: candidates starting with a ≥ 5-base homopolymer run (such as
  poly-A/T tails) must also hold up and rise ≥ 1.5× past the homopolymer (`L ≥ H + 1`),
  rejecting genomic poly-A/T tract artifacts (`homopolymer prefix`) while keeping genuine
  oligo(dT)-fused RT primers.

The cap is one value per run, the same for every candidate, k-mer and orientation. A per-candidate
cap over each candidate's own sites (which include its spikes) comes out higher, so strong
adapters' capped ratios here are lower than with such a cap (e.g. 37× instead of 72× for one
PRO-seq library), still far above 5.

`0` turns a check off, and `--cap-quantile 0` turns capping off (capped columns equal the
raw ones). Candidates are tried in rank order, so one that a hot locus put on top doesn't
hide a causal adapter below it. Candidates shorter than 8 bases get the raw rule only. The
report and the `call_check` column say why each candidate is or isn't called. If it names
one, correct with `kackle ... -f genome.fa --adapter SEQ`.

On six CD4 T-cell PRO-seq samples it named the TruSeq small-RNA 3′ adapter
(`TGGAATTCTCGG…`): 99–148× at TGGAA (z 13–15) and 530–835× at sites matching ≥ 8 bases.
No other candidate had z above 4.5. After kackle's correction, the same candidate fell to
1.7×.

Outputs:
- `PREFIX.kmers.tsv`; the capped ratio and z at the artifact base are the last two columns
  (`ratio_art_capped`, `z_art_capped`)
- `PREFIX.candidates.tsv`, with ratio and site count by match length. The robust statistics
  come after the original columns, which keep their places: `kmer_ratio_capped`,
  `kmer_z_capped`, `capped_ge5`, `capped_ge8`, `rise`, `ci_lo_ge8`, `ci_hi_ge8`,
  `capped_L3` … and `call_check` (`pass`, or the reasons it isn't called)
- `PREFIX.sums.npz`, the raw and capped sums, the cap and the bootstrap replicates
- `PREFIX.metaplot.1.png` … (`--metaplots N`, default 3; `0` turns them off): mean signal
  ±50 bases around the top distinct candidates' sites, one line per exact match length
  (3, 4, 5, 6–7, ≥ 8), on the same and the opposite strand. Values are in
  `PREFIX.metaplot.tsv`. A mispriming adapter shows a spike at the artifact base that grows
  with each matched base.
- a report on stdout

Candidates are also scored against the other strand's signal (`opposite`), which catches
swapped strand labels.

A whole-genome hg38 scan takes about 30 s on 16 threads at about 2 GB. Only the nonzero
signal bases are visited, and bigWigs are read sparsely, both strands at once, one chromosome
ahead. The cap needs one more pass over the bigWigs (reads only, keeping a histogram); the
capped sums need no per-site storage, since capping only changes the few bases and positions
above the cap, and the bootstrap only visits sites matching ≥ 8 bases of a candidate. On one hg38
PRO-seq library (16 threads, warm genome cache) that takes the scan from 17 s to 34 s and
from 1.9 to 2.2 GB: 14 s for the cap pass, about 3 s each for the capped sums and the
bootstrap. `--cap-quantile 0 --bootstrap 0` gives the old time. With `--genome-cache DIR` (optional) the genome is kept 2-bit packed, about 0.75 GB
for hg38. That skips the FASTA parse and brings later runs down to about 19 s. One cache
serves any candidate list.

### Metaplots

Generate before/after metaplots centered on motif starts:

```bash
kackle-metaplot \
  --before-pl-bw plus.bw --before-mn-bw minus.bw \
  --after-pl-bw out.plus.bw --after-mn-bw out.minus.bw \
  -f genome.fa -c chrom.sizes -o correction.metaplot
```

This writes `correction.metaplot.plus.png`, `correction.metaplot.minus.png`, and
the plotted values as `correction.metaplot.tsv`. BED6 motif sites can be
supplied with `-b sites.bed6` instead of FASTA. Chromosomes are processed in
parallel, in chunks of `--chunk-size` (default 10 Mb), with
`-w/--chrom-workers` workers (default `auto` = up to 4). A whole-genome hg38 plot
in FASTA mode takes about 50 seconds with 8 workers or 25 with 16, at about
0.25 GB per process.

## Benchmarking

To reproduce motif-backend timings:

```bash
uv run python benchmarks/motif_backends.py
```
