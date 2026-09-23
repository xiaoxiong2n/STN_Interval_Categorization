"""Shared data access and names for the released analysis."""
from pathlib import Path
import json
import numpy as np
import numerics

ROOT = Path(__file__).resolve().parent
NAMES = ('Linear', 'Auto-Bistable', 'Driven-Bistable')
DURATIONS = np.array([.60, 1.05, 1.26, 1.38, 1.62, 1.74, 1.95, 2.40])
COUNTS = dict(zip(NAMES, (6, 8, 10)))
XLIM = (-32.37001076538953, 313.32183098155116)
YLIM = (-86.70430684967039, 235.1913745681761)

def load():
    a = dict(np.load(ROOT/'data/pseudotrials.npz', allow_pickle=False))
    a['states'] = a['states'].astype(float)
    return a

def fits(path=None):
    return json.loads(Path(path or ROOT/'data/fitted_models.json').read_text())

def predict(name, model, x, q=None):
    x = np.asarray(x, dtype=float)
    q = np.ones(len(x)) if q is None else np.asarray(q, dtype=float)
    return (numerics.predict_linear(model, x, q) if name == 'Linear'
            else numerics.predict_bistable(model, x, q))

def correct_mask(a):
    return a['choice'] == np.where(a['duration'] < 1.5, 1, 2)

def interval_mask(a, duration):
    return (a['time'] >= 0) & (a['time'] <= duration + 1e-12)

def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=numerics.json_default), encoding='utf-8')

def selected_correct(a):
    ids = np.flatnonzero(correct_mask(a))
    rng = np.random.default_rng(20260812)
    return np.array(sorted(int(i) for d in DURATIONS for i in rng.choice(ids[np.isclose(a['duration'][ids], d)], 2, replace=False)))

def roots(name, model):
    if name == 'Linear':
        return np.linalg.solve(np.eye(2)-np.asarray(model['A']), model['b_tick'])[None, :]
    return numerics.fixed_points(model)

def evaluate(a, models):
    samples = numerics.collect_samples(a['states'], a['duration'], a['time'])
    rows = []
    for name in NAMES:
        residual = samples['x_next'] - predict(name, models[name]['model'], samples['x_curr'], samples['s_tick'])
        rss = float(np.sum(residual**2)); n = residual.size; variance = rss/n
        k = COUNTS[name]+1; bic = n*np.log(variance)+k*np.log(n)
        if rows:
            fit_term=n*np.log(rss/rows[0]['rss']); penalty=(k-7)*np.log(n)
        else:
            fit_term=penalty=0.
        rows.append(dict(model=name, dynamics_k=COUNTS[name], noise_k=1, bic_k=k,
                         rss=rss, scalar_observations=n, innovation_variance=variance,
                         bic=bic, fit_term=fit_term, complexity_term=penalty,
                         delta_bic=fit_term+penalty))
    return rows
