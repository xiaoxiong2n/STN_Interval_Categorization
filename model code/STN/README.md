# Pacemaker–Accumulator Model of STN Timing Dynamics

This repository contains the computational implementation of the **pacemaker–accumulator (PA) model** used to characterize STN timing-related neural dynamics and interval-judgment behavior.

The central idea of the model is that elapsed time is represented by an accumulating neural signal. STN activity is modeled as the combination of a pacemaker-driven accumulation process, cue-related responses, action-related dynamics, and trial-to-trial variability. At the time of the second cue, the accumulated activity is mapped onto a short-versus-long interval judgment.

The model is designed to account for both:

- **neural dynamics**, captured by the time course of STN activity; and
- **behavioral timing**, captured by psychometric responses across cue intervals.

For the full mathematical specification, parameter definitions, fitting procedure, and sensitivity analyses, please refer to the Methods of the accompanying manuscript.

---

## Model framework

Because neurons were not recorded simultaneously across all task conditions, we represent the observed diversity of timing responses using a **pseudo-population**.

The model contains nine pseudo-neuron types, each corresponding to a distinct timing-related response profile across the eight cue intervals. These types are modeling constructs rather than anatomical neuronal classes.

Within each recording session, the analysis proceeds at two complementary levels:

```text
Neural activity
      ↓
Pseudo-neuron dynamics
      ↓
Population composition
      ↓
Session-level psychometric behavior
```

### Pseudo-neuron dynamics

Each pseudo-neuron type describes how neural activity evolves during an interval.

Its activity combines:

```text
baseline activity
+ pacemaker-driven accumulation
+ cue-related responses
+ action-related activity
+ timing variability
```

The pacemaker component provides the accumulating timing signal used for interval judgment.

### Population representation

Different pseudo-neuron types contribute with different weights to the behavioral response of each recording session.

The session-level psychometric function is therefore modeled as a mixture of the nine pseudo-neuron response profiles.

### Experimental modulation

Experimental conditions are modeled by changing the rate of the pacemaker process.

The model therefore tests whether experimentally induced changes in STN timing dynamics can account for corresponding shifts in behavioral interval judgments.

---

## Analysis workflow

The computational analysis consists of three main stages:

```text
STN photometry / PSTH data
        ↓
Fit pseudo-neuron dynamics
        ↓
Estimate population composition
        ↓
Simulate neural activity and behavior
```

### 1. Fit pseudo-neuron dynamics

```bash
python learning_pseudo_population.py
```

This stage estimates the neural dynamics of the pseudo-neuron population from the recorded STN activity.

Output:

```text
data/pseudo_population_params.pkl
```

---

### 2. Estimate population composition

Population weights are estimated from the behavioral psychometric curves.

The main session-specific analysis can be run using:

```bash
python learning_sample_freq_9_per_session.py
```

or, for the interval-specific parameterization:

```bash
python learning_sample_freq_72_per_session.py
```

Corresponding population-level implementations shared across sessions are also provided:

```bash
python learning_sample_freq_9_all.py
python learning_sample_freq_72_all.py
```

The `9` and `72` implementations represent alternative parameterizations of the population mixture. They do not correspond to different biological models.

---

### 3. Generate model predictions

Predicted neural activity and behavioral responses are generated using:

```bash
python prediction_pseudo_population_pace_rate_9.py \
    --sample-mode per-session
```

or

```bash
python prediction_pseudo_population_pace_rate_72.py \
    --sample-mode per-session
```

The simulations generate predictions for the modeled experimental conditions and retain both:

- trial-level behavioral choices; and
- complete neural activity trajectories.

---

## Model outputs

### Behavioral predictions

The model generates psychometric curves describing the probability of short-versus-long interval judgments across cue intervals.

### Neural predictions

The model also generates full simulated STN activity trajectories, allowing the same model to be evaluated against both behavior and neural dynamics.

Generated figures are stored under:

```text
figs/
```

and include psychometric and neural-response plots.

---

## Input data

The default model input is:

```text
PhotometryDataForModelling/STN_PhotometryAll_PSTH_Sum.mat
```

The current dataset contains:

- 10 recording sessions;
- 8 cue intervals; and
- 126 time points per neural activity trajectory.

---

## Repository structure

```text
.
├── PhotometryDataForModelling/      # Neural data used for model fitting
├── data/                            # Fitted parameters and predictions
├── figs/                            # Model-generated figures
├── docs/                            # Additional documentation
├── bak/                             # Legacy implementations
│
├── Utils.py
├── learning_pseudo_population.py
├── learning_sample_freq_9_*.py
├── learning_sample_freq_72_*.py
├── prediction_pseudo_population_pace_rate_9.py
├── prediction_pseudo_population_pace_rate_72.py
└── data_trans.py
```

Scripts in the repository root constitute the current analysis pipeline.

---

## MATLAB export

Model parameters and predictions can be exported to MATLAB format using:

```bash
python data_trans.py
```

The corresponding `.mat` files are written to:

```text
data/
```

---

## Reproducibility

The optimization scripts support fixed random seeds.

For deterministic single-process runs, use:

```text
--seed 1234
--processes 1
```

Parallel execution is substantially faster but may introduce small run-to-run differences because of worker scheduling and random-number consumption.

---

## Regenerating figures

Existing predictions can be replotted without rerunning the model simulations:

```bash
python prediction_pseudo_population_pace_rate_9.py \
    --sample-mode per-session \
    --skip-prediction
```

The same option is available for the interval-specific implementation.

---

## Notes

The `data/` directory contains canonical model outputs. Some scripts overwrite existing files when rerun, so alternative output paths are recommended for testing or exploratory analyses.

The `bak/` directory contains earlier implementations and is retained for provenance; it is not part of the primary analysis pipeline.