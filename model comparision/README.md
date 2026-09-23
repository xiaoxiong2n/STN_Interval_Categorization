# STN population dynamics: linear and bistable model comparison

Minimal analysis and figure-reproduction code for **Extended Data Fig. 4
(Response Fig. 17)** and **Supplementary Response Fig. 1**. The models are
**Linear**, **Auto-Bistable** (autonomous), and **Driven-Bistable** (interval driven).

## Install and run

Tested with Python 3.12.14. Create an environment with Python 3.12, then run:

```bash
python -m pip install -r requirements.txt
python run.py
```

This regenerates stochastic summaries, checks the reported numerical results,
exports panel data as CSV/JSON, and draws both figures as PDF, SVG and PNG.
Results go to `outputs/`, which is excluded from Git. The input files are read-only.
Simulation uses a few minutes or less on a typical desktop; full constrained
refitting takes longer and depends on the machine.

To refit all three models from the included trajectories:

```bash
python fit.py
```

The default refit uses the original multi-start constrained SLSQP procedure,
1000 iterations per start and both reported-choice orientations. It writes
`outputs/refitted_models.json` and leaves the published parameters intact.
Previous feasible initialization parameters are supplied in `data/initialization.json`;
they are inputs to optimization, not the final parameters. Floating-point and
optimizer versions can affect an independently rerun optimum.

To simulate and export data from that refit, use a separate folder:

```bash
python simulate.py --models outputs/refitted_models.json --output outputs/refit
python source_data.py --models outputs/refitted_models.json --input outputs/refit
```

`plot.py` and `verify.py` intentionally target the published-model outputs from
`run.py`. They do not silently replace the published fits with a new refit.

## What is included

| File | Role |
|---|---|
| `data/pseudotrials.npz` | All 188 processed PC1-PC2 trajectories and condition labels |
| `data/fitted_models.json` | Published model parameters and likelihood metrics |
| `data/initialization.json` | Original optimization starts and constraint thresholds |
| `numerics.py` | Equations, likelihood, constraints and optimization routines |
| `common.py` | Input access, labels, transition evaluation and display selection |
| `fit.py` | Optional all-condition refit |
| `simulate.py` | Seeded short and extended stochastic simulations |
| `source_data.py` | Per-panel CSV/JSON export |
| `plot.py` | Numerical figure reconstruction |
| `verify.py` | Checks of data, BIC, RMSE and reaching counts |
| `run.py` | Complete published-fit reproduction entry point |
| `provenance.json` | Mapping of extracted routines to the final analysis source |

The package starts **after pseudotrial construction, global PCA and baseline
subtraction**. Raw spike recordings and the 176-neuron firing-rate tensor are
not included, so this package does not rerun neuron selection, pseudotrial
construction or PCA. It contains the complete 188 x 100 x 2 state array needed
to repeat the reported model fitting and simulations, not just group averages.
No full stochastic path ensembles, historical result folders or Illustrator
files are required. Large simulation intermediates are regenerated locally.

## Data dictionary

`pseudotrials.npz` contains numeric arrays readable with `numpy.load(...,
allow_pickle=False)`:

| Key | Shape | Meaning |
|---|---|---|
| `states` | 188 x 100 x 2 | Baseline-subtracted global PC1-PC2 coordinates, stored at original float32 precision |
| `duration` | 188 | Physical interval in seconds |
| `choice` | 188 | Reported short = 1; reported long = 2 |
| `time` | 100 | 50-ms bin centers, relative to the first cue, from -0.975 to 3.975 s |
| `cell_means` | 16 x 100 x 2 | Arithmetic condition means: eight ascending durations for choice 1, then choice 2 |
| `endpoints` | 16 x 2 | Last within-interval state of each condition mean |
| `pca_mean` | 1 x 176 | Saved neuron-space centering vector |
| `pca_axes` | 2 x 176 | Saved global PCA axes |
| `explained_variance` | 2 | Explained variance fractions for PC1 and PC2 |

Durations are 0.60, 1.05, 1.26, 1.38, 1.62, 1.74, 1.95 and 2.40 s.
The first four are physically short and the last four physically long. The
data contain 149 correct and 39 error pseudotrials, constructed from a common
176-neuron population across 16 sessions. Reported-short counts by duration
are 15, 18, 18, 24, 6, 4, 2, 2; reported-long counts are 1, 5, 7, 12, 18, 20, 20, 16.
Pseudotrial IDs are zero-based row indices. Source recording identifiers are
omitted from this minimal release.

## Analysis conventions

- All correct and error trajectories enter each shared model fit. No model is
  fitted separately by condition. The main figure displays correct trials;
  the supplementary figure displays all 16 duration-by-choice conditions.
- Dynamics are discrete 50-ms transitions. Fits use adjacent states within
  the pre-cue period (`q=0`) and within each timing interval (`q=1`), excluding
  transitions across these boundaries. There are 9022 two-dimensional transitions.
- The Linear model predicts `A @ z + b*q`. For the bistable models the cubic
  longitudinal drift and stable transverse drift are rotated into PC space.
  Driven-Bistable uses `q-1` in its root-centered parameterization, so the
  stored L/S/R roots belong to the interval-on field (`q=1`). Auto-Bistable
  has no input term. The saddle coordinate is fixed at zero to remove the
  redundant longitudinal translation parameter.
- Separatrix side constraints use all 16 reported-choice mean endpoints.
  Constraints and local discrete-time stability checks are retained in
  `numerics.py`; their numerical thresholds are in `initialization.json`.
- Dynamics parameter counts are 6, 8 and 10. One fitted isotropic innovation
  variance gives BIC counts 7, 9 and 11. With `n=18044` scalar residuals,
  `BIC = n*log(RSS/n) + k*log(n)`, omitting the common Gaussian constant.
- Short observed-duration simulations use seed 20260812 and 100 realizations
  per empirical start. Extended runs use seed 20260921 with the interval input
  held on for 600 stored states (599 transitions, 29.95 s after the start).
  The first state is the empirical first interval-bin state. The supplementary
  short curves are prefixes of the extended simulations.
- Terminal reaching uses the final 20-state mean within 10% of stable-root
  separation of either stable point. All 100 realizations per start enter the
  denominator. The code preserves the original divergence handling.
- Means and displayed coordinates are unsmoothed. Trial endpoints occur at
  their own physical durations. L/R are geometric root labels.

## Expected numerical results

| Quantity | Linear | Auto-Bistable | Driven-Bistable |
|---|---:|---:|---:|
| Delta BIC relative to Linear | 0 | 447.425661 | 89.740801 |
| Ensemble-mean rollout RMSE, all starts (PC units) | 55.76 | 64.71 | 56.19 |
| Ensemble-mean rollout RMSE, correct starts (PC units) | 54.49 | 64.87 | 54.92 |
| Terminal reaching, correct starts | — | 114/14900 | 134/14900 |
| Terminal reaching, all starts | — | 147/18800 | 172/18800 |

The stated RMSEs use the observed-duration, seed-20260812 simulations.
The 600-state terminal outcomes use seed 20260921.

## Figures and source data

The source-data export retains one panel per sheet-equivalent folder/table:
main a-c schematics, d empirical trajectories, e-g fitted fields, h BIC,
i terminal outcomes, and j-l rollouts. Supplementary a-d contain empirical
trajectories, means, starts and endpoints; e contains terminal outcomes and
f-h contain model rollouts. Each table has explicit condition and trial IDs.

The separately supplied Excel files contain the same exported numeric tables,
formatted according to the earlier panel-based source-data workbook. CSVs
provide a tool-independent way to regenerate their contents without an Excel
dependency. Workbook presentation titles may span columns; data headers and
records remain unmerged.

`plot.py` reproduces the scientific coordinates and panel order. The final
Illustrator artwork has manual typography and annotation placement that is
not reproduced pixel-for-pixel by the portable Matplotlib renderer. The
schematic a-c panels are illustrative fields, not the fitted fields in e-g.

## Verification performed for this release

The consolidated numerical core was extracted from the final fitting routines,
retaining their equations and constraints. A complete 1000-iteration-cap refit
recovered the published RSS values. All regenerated short means, displayed
short samples, extended prefixes and final-window averages matched the
corresponding saved final-analysis arrays exactly in the tested environment.
`verify.py` checks the expected summary values with explicit tolerances.
