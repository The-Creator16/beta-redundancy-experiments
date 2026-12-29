# Data, audits and table definitions

## Scope and provenance

The [original benchmark](https://github.com/The-Creator16/beta-redundancy-experiments/tree/d4c9d7e82cd8a6edfdff2218af9d6e3444a807c9)
supplied the scientific engine and all 12 experiment CSVs. The
[Zenodo record](https://doi.org/10.5281/zenodo.21140212) identifies the original
v1.0.0 software. The journal branch added audit data and an export workflow.

This copy revises the [journal snapshot](https://github.com/The-Creator16/beta-redundancy-experiments/tree/c817bb662048b6fa55343b348eee2b0c136d2976)
while preserving every archived numerical input. It includes
[Supplementary_Materials.pdf](Supplementary_Materials.pdf). The article is a
separate document. Both PDFs are independent of the figure and table builds.

Use `make experiments` to regenerate results under `results/rerun/`. Individual
runners use the same destination by default. Keep the published widths, order,
seeds and trial counts when comparing runs. For example, the guard audit first
consumes the W = 8 and 12 draws before comparing W = 16. The replay covers all
30 system and guard combinations at that width.

### Interpreting repeated runs

- **E4.** The stored `start_position` is the most significant exposed digit.
  Definition 3.2 uses the least significant digit $j$. For a burst of width $b$,
  use $j=\mathrm{start\_position}-b+1$ and reverse the mask. Thus the internal
  mask `(1, 1, 0)` in the example of Fig. S2 reads `(0, 1, 1)` in article order.
  The log-error plot uses each system's own base. A difference from Binary
  compares those native logarithms.
- **E5.** The archive has five placeholder rows for W = 4, b = 5, one per
  system. No such burst fits, so the recorded zero rates are undefined.
  Current runs omit these rows (135 valid burst groups instead of 140 rows)
  and list `2,3,4` in the W = 4 summary. Compare counts and rates on matching
  valid keys. The aggregate divides the sum of event counts by the sum of
  injections over valid sizes. Tables S5 and S6 use W = 16.
- **E6.** A trial contributes to conditional statistics only when an eligible
  substitution is made. A zero-injection row has empty conditional fields.
  The targeted audit uses exact keys and checks recovery of the original word.
- **E7.** The released `arithmetic_exactness_rate` uses the post-projection
  error criterion $|\Delta|<10^{-9}$. E2 also requires a successful admissible
  result and tests equality with exact keys. Guard settings use different
  operands from a shared stream. The W = 16 conclusions need separate checks
  at other widths.

## Two counting arguments for the golden ratio

### Distinct ambient values in Supplement S1.1

Let $c_n$ count the values of all length-$n$ binary strings in base
$\varphi=(1+\sqrt 5)/2$, allowing leading zeros. Each rewrite `011` to `100`
preserves value by $\varphi^2=\varphi+1$ and strictly increases lexicographic
order. A finite set of length-$n$ words therefore yields a terminal word
without `011` after finitely many rewrites.

Distinct terminal words have distinct values. At the first position where
two such words differ, the lexicographically smaller one has a zero. The
suffix after that zero contains no `11`, since the first such pair would
be preceded by a zero. In units of the differing position, each successive
pair of suffix positions contributes at most the weight of the first digit
in that pair. The finite suffix thus contributes strictly less than

$$
\varphi^{-1}+\varphi^{-3}+\cdots=\frac{\varphi^{-1}}{1-\varphi^{-2}}=1.
$$

It cannot offset the other word's leading difference of one unit. Consequently
each ambient value has exactly one terminal word. Such a word consists entirely
of ones, or has an initial run of ones (possibly empty), a zero and a suffix
of length $k$ with no `11`. The latter suffix has $F_{k+2}$ possibilities
by splitting on its first digit, with $F_0=0$ and $F_1=1$. Hence

$$
c_n=1+\sum_{k=0}^{n-1}F_{k+2}=F_{n+3}-1.
$$

This gives $c_0=1$, $c_1=2$ and $c_n=c_{n-1}+c_{n-2}+1$ for $n\ge 2$.
Reference [2] in the supplement studies the related question of how many
representations a given integer has.

### Uniform canonical density in E1

For canonical no-`11` words let $A_W(t)$ sum $t^k$ over words with $k$ ones.
Splitting by initial `0` or `10` gives $A_0=1$, $A_1=1+t$ and
$A_W=A_{W-1}+t A_{W-2}$. The dominant root near $t=1$ is
$\lambda(t)=(1+\sqrt{1+4t})/2$. Uniform sampling gives

$$
\lim_{W\to\infty}\frac{A'_W(1)}{W A_W(1)}
=\frac{\lambda'(1)}{\lambda(1)}
=\frac{1}{\varphi+2}\approx 0.276393.
$$

The reference line in the complete E1 plot shows this limit. At W = 24
the exact mean is $823800/(24\cdot121393)$, about 0.282759.
Table 1 reports the sample mean. For the E2 tail, both plot scripts sum
the histogram mass at costs $k\ge s$ for **every** integer threshold $s$,
including thresholds with no observed mass.

## Table selections

| Table | Inputs and selection |
| --- | --- |
| Journal 1 | Experiment 1, W=24 |
| Journal 2 | Experiments 3/4, W=24, normalized_errors. Single before Burst |
| Journal 3 | burst_mechanisms, W=24 |
| Journal 4 | Experiment 2, W=24. Success omitted because it is 1 |
| Journal 5 | guard_audit + tail_scales, W=16, Phi/T3/T4, g=0/16 |
| S1 | Experiment 1 full width sweep. Deficit normalized by alphabet size |
| S2 | Experiment 2, W=24. Includes success |
| S3 | Experiment 3, W=24, normalized errors |
| S4 | Experiment 4, W=24, normalized errors |
| S5 | Experiment 5, W=16, single injections |
| S6 | Experiment 5, W=16, burst injections |
| S7 | targeted_audit, all 15 configurations |
| S8 | Experiment 7, W=16, Phi/T3/T4, endpoints g=0/16 |
| S9 | guard_audit + tail_scales, floating workspace residuals |

Table 5 reports exact workspace zeros at g = 16, conditional on no upper
overflow. The audit verifies the exact counts. The CSV and Markdown include
`workspace_error_basis` as provenance. The TeX table marks exact zeros in
the value column. Table S9 retains the floating evaluation residuals of
order $10^{-14}$ to $10^{-13}$. The tail scale is a reference quantity with
no proved bound on total cascade loss. Exhaustive S5 and S6 use a simpler
repair interface than E3 and E4. Native costs count system-specific operations.

The builder reads floats using round-trip conversion. CSV retains the
unrounded values, while Markdown and LaTeX use display rounding. The
`tabular` fragments have local formatting and compact headings. The CSV column
names and Markdown tables give the full field names.

## Integrity checks and audit replays

Run commands from the repository root. `make audits` verifies the SHA-256
inventory, checks keys and counts, recomputes normalized errors and guard
tail scales in memory, and checks the saved summary. Integer comparisons are
exact. Floating comparisons use absolute tolerance $10^{-12}$ and zero
relative tolerance. Validation also runs under `python -O`.

`results/input_sha256.json` records 12 experiment CSVs, six audit CSVs and
the aggregate validation JSON. The full audit, `all` and `supplementary`
check all 19 files. `journal` checks the inventory and the 12 files in its
scope, which excludes E5, E6, the Signed NAF and targeted audits, and the
combined validation summary. Each export manifest records verified `inputs`,
build `sources` and generated `files` with SHA-256 digests. The manifest
excludes itself.

Git attributes keep the experiment CSVs and JSON files at LF and preserve the
original bytes of audit CSVs, including four CRLF files. If a checkout has
changed line endings already, restore the released files from a clean copy.
Investigate a checksum mismatch before publishing a new inventory.

To inspect independently recomputed tables and the summary in a separate
directory, run the following command.

```sh
python experiments/audit/validate_audits.py --repo . --out results/replay
```

The following optional commands repeat the more expensive audits.

```sh
python experiments/audit/audit_burst_mechanisms.py --repo . --out results/replay/burst_mechanisms.csv
python experiments/audit/audit_targeted_guard.py --repo . --out results/replay
python experiments/audit/audit_signed_naf_counts.py --output results/replay/signed_naf_exact_counts.csv
```

Compare the replay files against `results/audit/` by configuration and
column, using the tolerances above. `make audits` reads the published inputs
only. Passing the aggregate checks does not repeat the trials or establish
unrestricted termination.

## Environment and release checks

See [README.md](README.md#installation) for the setup. The export versions
can be installed together with pytest on Python 3.11+ using
`python -m pip install -r requirements.txt -c requirements-export-lock.txt`.
TeX is a separate system dependency. A verification run used Python 3.12.16,
NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8 and pdfTeX 1.40.26 on Linux.
PDF timestamps and font versions may vary. Compare the plotted values and
rendering when evaluating reproducibility.

```sh
make test
make smoke
make audits
make journal
make supplementary
make all
```

Inspect the manifests and rendered files. The width test compiles all 14
LaTeX tables in a 10 pt A4 article when pdfLaTeX is available. If the
publication selection changes, update the builder, [FIGURES.md](FIGURES.md)
and the table tests together.
