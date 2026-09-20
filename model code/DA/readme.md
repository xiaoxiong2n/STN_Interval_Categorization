# Reward Prediction Error (RPE) Model

Hybrid **PA–RPE framework** linking STN-derived timing signals to dopaminergic responses.  
Phasic dopamine activity at the second cue is modeled as Gaussian transients scaled by temporal surprise.  

---

## Core Components

1. **`get_estimated_time`**  
   - Compute subjective time under correct and error conditions across intervals.  
   - Sampling schemes differ across scripts (fixed, STN-learned, or STN-learned + fitted subjective time).  

2. **`DA_model(estimated_t, ws, sigma)`**  
   - Generate dopamine responses given estimated time `estimated_t`, weight parameter `ws`, and variability `sigma`.  

3. **`D_trial(t, t_hat, S_hat, sigma_K)`**  
   - Convert point responses into time‑resolved firing rate curves with a Gaussian kernel.  

4. **`loss(params)`**  
   - Compare model predictions with empirical data.  
   - Steps:  
     1. Estimate subjective timing (`get_estimated_time`)  
     2. Compute response magnitudes (`DA_model`)  
     3. Generate temporal predictions (`D_trial`)  
     4. Compare with PSTHs (`psth_correct_all`, `psth_error_all`) around ±5 samples of peak.  

5. **Genetic Algorithm Optimization**  
   - Implemented with [DEAP](https://github.com/DEAP/deap).  
   - Minimizes `loss`, supports parallel evaluation.  

---

## Scripts

 **`dopamine_STN.py`**  
   - STN-learned sampling rates from `sample_freq.pkl`.  
   - Outputs: `learned_sample_freq.pdf`, `learned_sample_freq_combine.pdf`  


---

## Data

- `../DA/dopamineData_peakB.mat` — experimental PSTHs (`psth_correct_all`, `psth_error_all`)  
- `./data/sample_freq.pkl` — STN-population-information  

---

## Usage

Uncomment in the script’s `main` function to run GA optimization:  

```python
ga_results = run_genetic_algorithm()
pd.to_pickle(ga_results, "data/DA.pkl")  # or "DA_learned_sample_freq.pkl"