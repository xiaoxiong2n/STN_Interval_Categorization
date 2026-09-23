"""Numerical core extracted from the final analysis.

Only names and imports were consolidated. Equations, constraints, SLSQP
initialization and the independent saddle-origin parameterization are retained.
See provenance.json for the original function/class names.
"""
from __future__ import annotations
from scipy.optimize import minimize
import argparse as argparse
import math as math
import numpy as np

def core_full_cue_mask(psth_time, cue_interval):
    """Return the mask for the full cue period."""
    psth_time = np.asarray(psth_time, dtype=float)
    cue_interval = float(cue_interval)
    return (psth_time >= 0.0) & (psth_time <= cue_interval + 1e-12)

def fit_collect_pre_and_cue_samples(states: np.ndarray, conditions: np.ndarray, time: np.ndarray) -> dict:
    """Collect unambiguous q=0 pre-first-cue and q=1 timing-interval transitions."""
    blocks = {key: [] for key in ('x_curr', 'x_next', 'dx', 's_tick', 'time', 'condition', 'trial_idx', 'phase')}
    pre_mask = np.asarray(time < 0.0, dtype=bool)
    for trial_index, condition in enumerate(conditions):
        phase_specs = (('pre_cue', pre_mask, 0.0), ('cue', core_full_cue_mask(time, float(condition)), 1.0))
        for phase, mask, q_value in phase_specs:
            phase_time = np.asarray(time[mask], dtype=float)
            path = np.asarray(states[trial_index, mask, :], dtype=float)
            if len(path) < 2:
                continue
            count = len(path) - 1
            blocks['x_curr'].append(path[:-1])
            blocks['x_next'].append(path[1:])
            blocks['dx'].append(path[1:] - path[:-1])
            blocks['s_tick'].append(np.full(count, q_value, dtype=float))
            blocks['time'].append(phase_time[:-1])
            blocks['condition'].append(np.full(count, condition, dtype=float))
            blocks['trial_idx'].append(np.full(count, trial_index, dtype=int))
            blocks['phase'].append(np.full(count, phase, dtype='U8'))
    return {key: np.concatenate(values, axis=0) for key, values in blocks.items()}

def core_rotation_matrix(phi):
    """Return the 2-D rotation matrix used by the bistable model."""
    c = float(np.cos(phi))
    s = float(np.sin(phi))
    return np.array([[c, -s], [s, c]], dtype=float)

def core_to_eta(x, center, phi):
    """Rotate world coordinates into the bistable coordinate frame."""
    x = np.asarray(x, dtype=float)
    center = np.asarray(center, dtype=float).reshape(1, 2)
    return (x - center) @ core_rotation_matrix(phi)

def core_dx_world_from_eta_increment(deta, phi):
    """Rotate increments from bistable coordinates back to world coordinates."""
    return np.asarray(deta, dtype=float) @ core_rotation_matrix(phi).T

def core_predict_next_bistable_standard(model, x_curr, s_tick):
    """Predict one-step transitions for the rotated 2-D bistable standard form."""
    x_curr = np.asarray(x_curr, dtype=float)
    s_tick = np.asarray(s_tick, dtype=float).reshape(-1)
    eta = core_to_eta(x_curr, model['center'], model['phi'])
    eta1 = eta[:, 0]
    eta2 = eta[:, 1]
    d_eta1 = -float(model['k']) * (eta1 - float(model['x_left'])) * (eta1 - float(model['x_sep'])) * (eta1 - float(model['x_right'])) + float(model['beta1']) * s_tick
    d_eta2 = -float(model['lam']) * (eta2 - float(model['m']) * eta1) + float(model['beta2']) * s_tick
    dx = core_dx_world_from_eta_increment(np.column_stack([d_eta1, d_eta2]), model['phi'])
    return x_curr + dx

def fit_predict_alternative(model: dict, x_curr: np.ndarray, q_tick: np.ndarray) -> np.ndarray:
    """Predict using roots parameterized for the timing-interval effective field."""
    x_curr = np.asarray(x_curr, dtype=float)
    q_tick = np.asarray(q_tick, dtype=float)
    if bool(model.get('cue_driven', False)):
        input_coordinate = q_tick - 1.0
    else:
        input_coordinate = np.zeros(len(x_curr), dtype=float)
    return core_predict_next_bistable_standard(model, x_curr, input_coordinate)

core_GRID_BINS = 13

core_MIN_POINTS_PER_CELL = 10

core_SUPPORT_DILATION_STEPS = 1

def core_dilate_boolean_mask(mask, radius=1):
    """Return a small-neighborhood dilation for a 2-D boolean mask."""
    mask = np.asarray(mask, dtype=bool)
    if radius <= 0 or mask.size == 0 or (not np.any(mask)):
        return np.asarray(mask, dtype=bool)
    out = np.zeros_like(mask, dtype=bool)
    xs, ys = np.where(mask)
    for ix, iy in zip(xs, ys):
        x_lo = max(int(ix) - radius, 0)
        x_hi = min(int(ix) + radius + 1, mask.shape[0])
        y_lo = max(int(iy) - radius, 0)
        y_hi = min(int(iy) + radius + 1, mask.shape[1])
        out[x_lo:x_hi, y_lo:y_hi] = True
    return out

def core_build_occupied_support_grid(points, grid_bins=core_GRID_BINS, min_points=core_MIN_POINTS_PER_CELL, pad_frac=0.03, dilation_steps=core_SUPPORT_DILATION_STEPS):
    """Build a 2-D occupancy grid from visited trajectory states."""
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        empty_mask = np.zeros((grid_bins, grid_bins), dtype=bool)
        return dict(x_edges=np.linspace(-1.0, 1.0, grid_bins + 1), y_edges=np.linspace(-1.0, 1.0, grid_bins + 1), counts=np.zeros((grid_bins, grid_bins), dtype=int), occupied_mask=empty_mask, dilated_mask=empty_mask.copy(), cell_size=np.array([2.0 / grid_bins, 2.0 / grid_bins], dtype=float))
    span = np.ptp(points, axis=0)
    span = np.where(span <= 1e-09, 1.0, span)
    x_edges = np.linspace(float(np.min(points[:, 0]) - pad_frac * span[0]), float(np.max(points[:, 0]) + pad_frac * span[0]), grid_bins + 1)
    y_edges = np.linspace(float(np.min(points[:, 1]) - pad_frac * span[1]), float(np.max(points[:, 1]) + pad_frac * span[1]), grid_bins + 1)
    counts = np.zeros((grid_bins, grid_bins), dtype=int)
    x_idx = np.searchsorted(x_edges, points[:, 0], side='right') - 1
    y_idx = np.searchsorted(y_edges, points[:, 1], side='right') - 1
    x_idx = np.clip(x_idx, 0, grid_bins - 1)
    y_idx = np.clip(y_idx, 0, grid_bins - 1)
    for ix, iy in zip(x_idx, y_idx):
        counts[int(ix), int(iy)] += 1
    occupied_mask = counts >= int(min_points)
    dilated_mask = core_dilate_boolean_mask(occupied_mask, radius=int(dilation_steps))
    cell_size = np.array([x_edges[1] - x_edges[0], y_edges[1] - y_edges[0]], dtype=float)
    return dict(x_edges=np.asarray(x_edges, dtype=float), y_edges=np.asarray(y_edges, dtype=float), counts=np.asarray(counts, dtype=int), occupied_mask=np.asarray(occupied_mask, dtype=bool), dilated_mask=np.asarray(dilated_mask, dtype=bool), cell_size=np.asarray(cell_size, dtype=float))

def constraint_occupied_support_centers(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    support = core_build_occupied_support_grid(points)
    occupied = np.asarray(support['occupied_mask'], dtype=bool)
    indices = np.argwhere(occupied)
    x_edges = np.asarray(support['x_edges'], dtype=float)
    y_edges = np.asarray(support['y_edges'], dtype=float)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    if len(indices):
        centers = np.column_stack([x_centers[indices[:, 0]], y_centers[indices[:, 1]]])
    else:
        centers = np.asarray(points, dtype=float)
    return (centers, np.asarray(support['cell_size'], dtype=float))

def comparison_predict_next_bistable_autonomous(model, x_curr):
    """Predict one step for the autonomous bistable model."""
    x_curr = np.asarray(x_curr, dtype=float)
    zero_tick = np.zeros(len(x_curr), dtype=float)
    return core_predict_next_bistable_standard(model, x_curr, zero_tick)

def core_bistable_zero_input_points(model):
    """Return the zero-input fixed-point locations implied by the root-form axis."""
    eta = np.array([[float(model['x_left']), float(model['m']) * float(model['x_left'])], [float(model['x_sep']), float(model['m']) * float(model['x_sep'])], [float(model['x_right']), float(model['m']) * float(model['x_right'])]], dtype=float)
    return np.asarray(model['center'], dtype=float)[None, :] + eta @ core_rotation_matrix(model['phi']).T

class constraint_ConstrainedBistableProblem:
    """Normalized objective and inequality constraints for one session."""
    constraint_names = ('gap_left', 'gap_right', 'cubic_strength', 'left_stability', 'right_stability', 'transverse_stability', 'saddle_instability', 'transition_left_coverage', 'transition_right_coverage', 'trial_left_coverage', 'trial_right_coverage', 'root_L_support', 'root_S_support', 'root_R_support')

    def __init__(self, samples: dict, min_gap_frac: float, min_strength: float, min_stability: float, min_coverage: float, support_radius_cells: float) -> None:
        self.x_curr = np.asarray(samples['x_curr'], dtype=float)
        self.x_next = np.asarray(samples['x_next'], dtype=float)
        self.dx_true = np.asarray(samples['dx'], dtype=float)
        self.trial_idx = np.asarray(samples['trial_idx'], dtype=int)
        self.trial_order = np.argsort(self.trial_idx, kind='stable')
        sorted_trial_idx = self.trial_idx[self.trial_order]
        _, self.trial_starts, self.trial_counts = np.unique(sorted_trial_idx, return_index=True, return_counts=True)
        self.origin = np.mean(self.x_curr, axis=0)
        ranges = np.ptp(self.x_curr, axis=0)
        self.scale = max(float(np.max(ranges)), float(np.sqrt(np.mean(self.x_curr ** 2))), 1e-06)
        self.error_scale = max(float(np.mean(self.dx_true ** 2)), 1e-08)
        self.support_centers, self.cell_size = constraint_occupied_support_centers(self.x_curr)
        self.min_gap_frac = float(min_gap_frac)
        self.min_strength = float(min_strength)
        self.min_stability = float(min_stability)
        self.min_coverage = float(min_coverage)
        self.support_radius_cells = float(support_radius_cells)

    def trial_projection_medians(self, values: np.ndarray) -> np.ndarray:
        """Compute per-trial medians without repeatedly scanning every sample."""
        sorted_values = np.asarray(values, dtype=float)[self.trial_order]
        return np.asarray([np.median(sorted_values[start:start + count]) for start, count in zip(self.trial_starts, self.trial_counts)], dtype=float)

    def decode(self, z: np.ndarray) -> dict:
        z = np.asarray(z, dtype=float)
        center = self.origin + self.scale * z[:2]
        x_left = self.scale * float(z[3])
        gap_left = self.scale * math.exp(float(z[4]))
        gap_right = self.scale * math.exp(float(z[5]))
        return dict(center=np.asarray(center, dtype=float), phi=float(z[2]), x_left=x_left, x_sep=x_left + gap_left, x_right=x_left + gap_left + gap_right, k=math.exp(float(z[6])) / (self.scale * self.scale), lam=math.exp(float(z[7])), m=float(z[8]), beta1=0.0, beta2=0.0, kind='bistable_autonomous')

    def encode(self, model: dict) -> np.ndarray:
        gap_left = max(float(model['x_sep']) - float(model['x_left']), 1e-08)
        gap_right = max(float(model['x_right']) - float(model['x_sep']), 1e-08)
        return np.asarray([*(np.asarray(model['center'], dtype=float) - self.origin) / self.scale, float(model['phi']), float(model['x_left']) / self.scale, math.log(gap_left / self.scale), math.log(gap_right / self.scale), math.log(max(float(model['k']) * self.scale * self.scale, 1e-08)), math.log(max(float(model['lam']), 1e-08)), float(model['m'])], dtype=float)

    def objective(self, z: np.ndarray) -> float:
        model = self.decode(z)
        pred = comparison_predict_next_bistable_autonomous(model, self.x_curr)
        return float(np.mean((pred - self.x_next) ** 2) / self.error_scale)

    def details(self, z: np.ndarray) -> dict:
        model = self.decode(z)
        eta = core_to_eta(self.x_curr, model['center'], model['phi'])
        eta1 = np.asarray(eta[:, 0], dtype=float)
        span = max(float(np.ptp(eta1)), 1e-08)
        tolerance = span / float(core_GRID_BINS)
        trial_medians = self.trial_projection_medians(eta1)
        p = self.min_coverage
        trans_lo, trans_hi = np.quantile(eta1, [p, 1.0 - p])
        trial_lo, trial_hi = np.quantile(trial_medians, [p, 1.0 - p])
        gap_left = float(model['x_sep'] - model['x_left'])
        gap_right = float(model['x_right'] - model['x_sep'])
        k = float(model['k'])
        lam = float(model['lam'])
        left_axis_eig = 1.0 - k * gap_left * (gap_left + gap_right)
        right_axis_eig = 1.0 - k * gap_right * (gap_left + gap_right)
        saddle_axis_eig = 1.0 + k * gap_left * gap_right
        transverse_eig = 1.0 - lam
        root_points = core_bistable_zero_input_points(model)
        root_distances = []
        for point in root_points:
            normalized = (self.support_centers - point[None, :]) / self.cell_size[None, :]
            root_distances.append(float(np.min(np.linalg.norm(normalized, axis=1))))
        values = np.asarray([gap_left / span - self.min_gap_frac, gap_right / span - self.min_gap_frac, k * span * span - self.min_strength, 1.0 - self.min_stability - abs(left_axis_eig), 1.0 - self.min_stability - abs(right_axis_eig), 1.0 - self.min_stability - abs(transverse_eig), saddle_axis_eig - (1.0 + self.min_stability), (float(model['x_sep']) - tolerance - float(trans_lo)) / span, (float(trans_hi) - float(model['x_sep']) - tolerance) / span, (float(model['x_sep']) - tolerance - float(trial_lo)) / span, (float(trial_hi) - float(model['x_sep']) - tolerance) / span, self.support_radius_cells - root_distances[0], self.support_radius_cells - root_distances[1], self.support_radius_cells - root_distances[2]], dtype=float)
        transition_left = float(np.mean(eta1 < float(model['x_sep']) - tolerance))
        transition_right = float(np.mean(eta1 > float(model['x_sep']) + tolerance))
        trial_left = float(np.mean(trial_medians < float(model['x_sep']) - tolerance))
        trial_right = float(np.mean(trial_medians > float(model['x_sep']) + tolerance))
        return dict(values=values, named={name: float(value) for name, value in zip(self.constraint_names, values)}, support_span=span, tolerance=tolerance, gap_left_frac=gap_left / span, gap_right_frac=gap_right / span, k_span2=k * span * span, left_axis_eigenvalue=left_axis_eig, right_axis_eigenvalue=right_axis_eig, saddle_axis_eigenvalue=saddle_axis_eig, transverse_eigenvalue=transverse_eig, root_support_distances=root_distances, transition_left_fraction=transition_left, transition_right_fraction=transition_right, trial_left_fraction=trial_left, trial_right_fraction=trial_right)

    def constraints(self, z: np.ndarray) -> np.ndarray:
        return self.details(z)['values']

    def initial_seed(self, phi: float) -> np.ndarray:
        center = np.asarray(self.origin, dtype=float)
        eta = core_to_eta(self.x_curr, center, phi)
        eta1 = np.asarray(eta[:, 0], dtype=float)
        eta2 = np.asarray(eta[:, 1], dtype=float)
        span = max(float(np.ptp(eta1)), 1e-08)
        tolerance = span / float(core_GRID_BINS)
        trial_medians = self.trial_projection_medians(eta1)
        p = self.min_coverage
        lower = max(float(np.quantile(eta1, p)), float(np.quantile(trial_medians, p))) + tolerance
        upper = min(float(np.quantile(eta1, 1.0 - p)), float(np.quantile(trial_medians, 1.0 - p))) - tolerance
        sep = 0.5 * (lower + upper) if lower <= upper else float(np.median(eta1))
        gap = max(0.16 * span, 1e-06)
        denom = float(np.dot(eta1, eta1))
        m = float(np.dot(eta1, eta2) / denom) if denom > 1e-12 else 0.0
        model = dict(center=center, phi=float(phi), x_left=sep - gap, x_sep=sep, x_right=sep + gap, k=0.5 / (span * span), lam=0.15, m=float(np.clip(m, -3.0, 3.0)))
        return self.encode(model)

class fit_AlternativeBistableProblem(constraint_ConstrainedBistableProblem):
    """Constrained field whose roots describe the effective q=1 dynamics."""

    def __init__(self, samples: dict, *, cue_driven: bool, **kwargs) -> None:
        self.fit_x_curr = np.asarray(samples['x_curr'], dtype=float)
        self.fit_x_next = np.asarray(samples['x_next'], dtype=float)
        self.fit_dx_true = np.asarray(samples['dx'], dtype=float)
        self.q_tick = np.asarray(samples['s_tick'], dtype=float)
        cue_mask = self.q_tick > 0.5
        cue_samples = {key: np.asarray(value)[cue_mask] for key, value in samples.items() if np.asarray(value).shape[:1] == cue_mask.shape}
        super().__init__(cue_samples, **kwargs)
        self.fit_error_scale = max(float(np.mean(self.fit_dx_true ** 2)), 1e-08)
        self.cue_driven = bool(cue_driven)

    def decode(self, z: np.ndarray) -> dict:
        z = np.asarray(z, dtype=float)
        expected = 10 if self.cue_driven else 8
        if len(z) != expected:
            raise ValueError(f'Expected {expected} independent parameters, got {len(z)}')
        legacy = np.insert(z[:8], 3, -np.exp(z[3]))
        model = super().decode(legacy)
        if self.cue_driven:
            model['beta1'] = self.scale * float(z[8])
            model['beta2'] = self.scale * float(z[9])
        model['cue_driven'] = self.cue_driven
        model['fixed_point_reference'] = 'cue_on_effective_field'
        model['coordinate_gauge'] = 'saddle_origin_x_sep_zero'
        model['kind'] = 'bistable_cue_driven_cue_on_parameterized' if self.cue_driven else 'bistable_autonomous'
        return model

    def encode(self, model: dict) -> np.ndarray:
        model = dict(model)
        shift = float(model['x_sep'])
        model['center'] = np.asarray(model['center']) + core_rotation_matrix(model['phi']) @ np.array([shift, model['m'] * shift])
        for key in ('x_left', 'x_sep', 'x_right'):
            model[key] = float(model[key]) - shift
        encoded = np.delete(super().encode(model), 3)
        if not self.cue_driven:
            return encoded
        return np.append(encoded, [float(model.get('beta1', 0.0)) / self.scale, float(model.get('beta2', 0.0)) / self.scale])

    def objective(self, z: np.ndarray) -> float:
        model = self.decode(z)
        predicted = fit_predict_alternative(model, self.fit_x_curr, self.q_tick)
        return float(np.mean((predicted - self.fit_x_next) ** 2) / self.fit_error_scale)

    def seed_from_model(self, model: dict) -> np.ndarray:
        model = dict(model)
        model.setdefault('beta1', 0.0)
        model.setdefault('beta2', 0.0)
        if self.cue_driven:
            cue_on = dict(model, beta1=0.0, beta2=0.0, cue_driven=False)
            predicted = comparison_predict_next_bistable_autonomous(cue_on, self.fit_x_curr)
            drift_eta = (predicted - self.fit_x_curr) @ core_rotation_matrix(model['phi'])
            true_eta = self.fit_dx_true @ core_rotation_matrix(model['phi'])
            pre = self.q_tick < 0.5
            if np.any(pre):
                beta = np.mean(drift_eta[pre] - true_eta[pre], axis=0)
                model['beta1'] = float(beta[0])
                model['beta2'] = float(beta[1])
        return self.encode(model)

def fit_axis_angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    cosine = abs(float(np.dot(first, second))) / max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1e-12)
    return float(np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0))))

class fit_OriginalGeometryProblem(fit_AlternativeBistableProblem):
    """Timing-interval separatrix angle plus short/long condition-mean separation."""
    constraint_names = constraint_ConstrainedBistableProblem.constraint_names + ('separatrix_angle', 'short_endpoint_means_left', 'long_endpoint_means_right')

    def __init__(self, *args, reference_axis: np.ndarray, endpoint_means: np.ndarray, short_left: bool, min_angle_deg: float, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        axis = np.asarray(reference_axis, dtype=float)
        self.reference_axis = axis / np.linalg.norm(axis)
        self.endpoint_means = np.asarray(endpoint_means, dtype=float)
        self.short_left = bool(short_left)
        self.min_angle_deg = float(min_angle_deg)
        self.max_abs_cosine_sq = float(np.cos(np.radians(min_angle_deg)) ** 2)

    def details(self, z: np.ndarray) -> dict:
        details = super().details(z)
        model = self.decode(z)
        phi = float(model['phi'])
        separatrix_axis = np.asarray([-np.sin(phi), np.cos(phi)], dtype=float)
        cosine = float(np.dot(separatrix_axis, self.reference_axis))
        angle_value = self.max_abs_cosine_sq - cosine * cosine
        projected = core_to_eta(self.endpoint_means, model['center'], model['phi'])[:, 0]
        split = len(projected) // 2
        short_values = projected[:split]
        long_values = projected[split:]
        sep = float(model['x_sep'])
        span = float(details['support_span'])
        if self.short_left:
            side_values = np.asarray([(sep - float(np.max(short_values))) / span, (float(np.min(long_values)) - sep) / span])
        else:
            side_values = np.asarray([(float(np.min(short_values)) - sep) / span, (sep - float(np.max(long_values))) / span])
        values = np.concatenate([np.asarray(details['values'], dtype=float), [angle_value], side_values])
        details.update(values=values, named={name: float(value) for name, value in zip(self.constraint_names, values)}, separatrix_angle_deg=fit_axis_angle_degrees(separatrix_axis, self.reference_axis), short_left=self.short_left, condition_endpoint_eta1=projected)
        return details

def fit_threshold_kwargs(thresholds: dict) -> dict:
    return {'min_gap_frac': float(thresholds['min_gap_frac']), 'min_strength': float(thresholds['min_strength']), 'min_stability': float(thresholds['min_stability']), 'min_coverage': float(thresholds['min_coverage']), 'support_radius_cells': float(thresholds['support_radius_cells'])}

def fit_bounds_for(problem: fit_AlternativeBistableProblem) -> list[tuple[float, float]]:
    log_small = math.log(0.0001)
    bounds = [(-4.0, 4.0), (-4.0, 4.0), (-4.0 * math.pi, 4.0 * math.pi), (-8.0, 8.0), (log_small, math.log(8.0)), (log_small, math.log(8.0)), (math.log(1e-05), math.log(100.0)), (math.log(0.0001), math.log(3.0)), (-8.0, 8.0)]
    del bounds[3]
    if problem.cue_driven:
        bounds.extend([(-1.5, 1.5), (-1.5, 1.5)])
    return bounds

constraint_CONSTRAINT_TOL = 0.0005

def core_points_on_occupied_support(points, support, use_dilated=True):
    """Test whether query points fall on the occupied 2-D trajectory support."""
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    x_edges = np.asarray(support['x_edges'], dtype=float)
    y_edges = np.asarray(support['y_edges'], dtype=float)
    mask = np.asarray(support['dilated_mask'] if use_dilated else support['occupied_mask'], dtype=bool)
    grid_bins = mask.shape[0]
    inside = (points[:, 0] >= x_edges[0]) & (points[:, 0] <= x_edges[-1]) & (points[:, 1] >= y_edges[0]) & (points[:, 1] <= y_edges[-1])
    x_idx = np.searchsorted(x_edges, points[:, 0], side='right') - 1
    y_idx = np.searchsorted(y_edges, points[:, 1], side='right') - 1
    x_idx = np.clip(x_idx, 0, grid_bins - 1)
    y_idx = np.clip(y_idx, 0, grid_bins - 1)
    hits = np.zeros(len(points), dtype=bool)
    for idx in range(len(points)):
        if not inside[idx]:
            continue
        hits[idx] = bool(mask[int(x_idx[idx]), int(y_idx[idx])])
    return hits

def constraint_augment_model(model: dict, problem: constraint_ConstrainedBistableProblem, details: dict) -> dict:
    model = dict(model)
    eta = core_to_eta(problem.x_curr, model['center'], model['phi'])
    points = core_bistable_zero_input_points(model)
    support = core_build_occupied_support_grid(problem.x_curr)
    hits = core_points_on_occupied_support(points, support, use_dilated=False)
    model.update(eta_support_min=float(np.min(eta[:, 0])), eta_support_max=float(np.max(eta[:, 0])), support_span=float(details['support_span']), gap_left=float(model['x_sep'] - model['x_left']), gap_right=float(model['x_right'] - model['x_sep']), min_gap_frac=float(min(details['gap_left_frac'], details['gap_right_frac'])), k_span2=float(details['k_span2']), zero_input_points=np.asarray(points, dtype=float), zero_input_points_on_support=[bool(value) for value in hits], meaningful_zero_input_bistable=bool(np.all(hits)), strict_bistable_candidate=True, constrained_fit=True)
    return model

def fit_optimize_problem(problem: fit_AlternativeBistableProblem, starts: list[np.ndarray], maxiter: int) -> tuple[dict, dict]:
    bounds = fit_bounds_for(problem)
    candidates = []
    attempts = []
    constraint = {'type': 'ineq', 'fun': problem.constraints}
    for start_index, start in enumerate(starts):
        start = np.asarray([np.clip(value, lo, hi) for value, (lo, hi) in zip(start, bounds)], dtype=float)
        initial_details = problem.details(start)
        initial_min = float(np.min(initial_details['values']))
        if initial_min >= -constraint_CONSTRAINT_TOL:
            initial_obj = float(problem.objective(start))
            initial_attempt = dict(start_index=start_index, optimizer_success=True, feasible=True, objective=initial_obj, minimum_constraint=initial_min, iterations=0, message='Retained feasible initialization before optimization')
            candidates.append((True, initial_obj, initial_min, start.copy(), initial_details, initial_attempt))
        try:
            result = minimize(problem.objective, start, method='SLSQP', bounds=bounds, constraints=[constraint], options={'maxiter': int(maxiter), 'ftol': 1e-10, 'disp': False})
            fitted = np.asarray(result.x, dtype=float)
            optimizer_success = bool(result.success)
            message = str(result.message)
            iterations = int(getattr(result, 'nit', 0))
        except Exception as error:
            fitted = start
            optimizer_success = False
            message = f'{type(error).__name__}: {error}'
            iterations = 0
        details = problem.details(fitted)
        objective = float(problem.objective(fitted))
        minimum_constraint = float(np.min(details['values']))
        feasible = bool(minimum_constraint >= -constraint_CONSTRAINT_TOL)
        attempt = {'start_index': int(start_index), 'optimizer_success': optimizer_success, 'feasible': feasible, 'objective': objective, 'minimum_constraint': minimum_constraint, 'iterations': iterations, 'message': message}
        attempts.append(attempt)
        candidates.append((feasible, objective, minimum_constraint, fitted, details, attempt))
    feasible = [candidate for candidate in candidates if candidate[0]]
    selected = min(feasible, key=lambda candidate: candidate[1]) if feasible else max(candidates, key=lambda candidate: (candidate[2], -candidate[1]))
    is_feasible, objective, minimum_constraint, fitted, details, attempt = selected
    model = constraint_augment_model(problem.decode(fitted), problem, details)
    model['cue_on_fixed_points'] = core_bistable_zero_input_points(model)
    beta_eta = np.asarray([model.get('beta1', 0.0), model.get('beta2', 0.0)])
    model['cue_drive_eta'] = beta_eta
    model['cue_drive_world'] = core_dx_world_from_eta_increment(beta_eta[None, :], model['phi'])[0]
    dynamical_parameter_count = 10 if problem.cue_driven else 8
    model['parameter_count'] = dynamical_parameter_count
    model['dynamical_parameter_count'] = dynamical_parameter_count
    model['noise_parameter_count'] = 1
    model['bic_parameter_count'] = dynamical_parameter_count + 1
    return (model, {'feasible': bool(is_feasible), 'objective': float(objective), 'minimum_constraint': float(minimum_constraint), 'selected_start_index': int(attempt['start_index']), 'constraints': details, 'attempts': attempts})

def fit_fit_original_geometry(samples: dict, initial_models: list[dict], endpoint_means: np.ndarray, endpoint_axis: np.ndarray, thresholds: dict, args: argparse.Namespace, cue_driven: bool=True) -> tuple[dict, dict]:
    candidates = []
    reference_phi = float(np.arctan2(endpoint_axis[1], endpoint_axis[0]))
    for short_left in (True, False):
        problem = fit_OriginalGeometryProblem(samples, cue_driven=cue_driven, reference_axis=endpoint_axis, endpoint_means=endpoint_means, short_left=short_left, min_angle_deg=args.minimum_angle_deg, **fit_threshold_kwargs(thresholds))
        starts = [problem.seed_from_model(model) for model in initial_models]
        starts.extend((problem.initial_seed(reference_phi + offset) for offset in (0.0, math.pi, math.radians(12.0), -math.radians(12.0))))
        model, metadata = fit_optimize_problem(problem, starts[:max(args.max_starts, 1)], args.maxiter)
        metadata['orientation'] = 'short_left' if short_left else 'short_right'
        candidates.append((metadata['feasible'], metadata['objective'], model, metadata))
    feasible = [candidate for candidate in candidates if candidate[0]]
    selected = min(feasible or candidates, key=lambda candidate: candidate[1])
    model, metadata = (selected[2], dict(selected[3]))
    metadata['orientation_attempts'] = [candidate[3] for candidate in candidates]
    return (model, metadata)

def fit_information_metrics(model: dict, samples: dict, dynamical_parameter_count: int) -> dict:
    predicted = fit_predict_alternative(model, samples['x_curr'], samples['s_tick'])
    residual = np.asarray(samples['x_next'], dtype=float) - predicted
    rss = float(np.sum(residual ** 2))
    n_observations = int(residual.size)
    variance = max(rss / n_observations, 1e-30)
    noise_parameter_count = 1
    bic_parameter_count = dynamical_parameter_count + noise_parameter_count
    bic = float(n_observations * np.log(variance) + np.log(n_observations) * bic_parameter_count)
    return {'field_rss': rss, 'field_bic': bic, 'field_r2': float(1.0 - rss / max(float(np.sum(samples['dx'] ** 2)), 1e-30)), 'n_field_observations': n_observations, 'innovation_variance': float(variance), 'dynamical_parameter_count': int(dynamical_parameter_count), 'noise_parameter_count': noise_parameter_count, 'bic_parameter_count': int(bic_parameter_count), 'parameter_count': int(bic_parameter_count)}

core_REGULARIZATION = 0.0001

def core_fit_linear_qtick_model(samples, reg=core_REGULARIZATION, fit_intercept=True):
    """Fit x_{t+1} = A x_t + b s_tick(t) [+ c]."""
    x_curr = np.asarray(samples['x_curr'], dtype=float)
    x_next = np.asarray(samples['x_next'], dtype=float)
    s_tick = np.asarray(samples['s_tick'], dtype=float).reshape(-1, 1)
    if fit_intercept:
        Phi = np.column_stack([x_curr, s_tick, np.ones(len(x_curr), dtype=float)])
        penalties = np.diag([float(reg), float(reg), float(reg), 0.0])
    else:
        Phi = np.column_stack([x_curr, s_tick])
        penalties = np.diag([float(reg), float(reg), float(reg)])
    lhs = Phi.T @ Phi + penalties
    rhs = Phi.T @ x_next
    beta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    if fit_intercept:
        c = np.asarray(beta[3, :], dtype=float)
    else:
        c = np.zeros(x_next.shape[1], dtype=float)
    return dict(kind='linear_qtick', A=np.asarray(beta[:2, :].T, dtype=float), b_tick=np.asarray(beta[2, :], dtype=float), c=c, has_intercept=bool(fit_intercept))

def core_predict_next_linear_qtick(model, x_curr, s_tick):
    """Predict one-step transitions for the linear q_tick model."""
    x_curr = np.asarray(x_curr, dtype=float)
    s_tick = np.asarray(s_tick, dtype=float).reshape(-1)
    c = np.asarray(model.get('c', np.zeros(np.asarray(model['A'], dtype=float).shape[0], dtype=float)), dtype=float)
    return x_curr @ np.asarray(model['A'], dtype=float).T + s_tick[:, None] * np.asarray(model['b_tick'], dtype=float)[None, :] + c[None, :]

def fit_linear_metrics(samples: dict) -> tuple[dict, dict]:
    model = core_fit_linear_qtick_model(samples, fit_intercept=False)
    predicted = core_predict_next_linear_qtick(model, samples['x_curr'], samples['s_tick'])
    residual = samples['x_next'] - predicted
    rss = float(np.sum(residual ** 2))
    n_observations = int(residual.size)
    variance = max(rss / n_observations, 1e-30)
    dynamical_parameter_count = 6
    noise_parameter_count = 1
    bic_parameter_count = dynamical_parameter_count + noise_parameter_count
    return (model, {'field_rss': rss, 'field_bic': float(n_observations * np.log(variance) + np.log(n_observations) * bic_parameter_count), 'field_r2': float(1.0 - rss / max(float(np.sum(samples['dx'] ** 2)), 1e-30)), 'n_field_observations': n_observations, 'innovation_variance': float(variance), 'dynamical_parameter_count': dynamical_parameter_count, 'noise_parameter_count': noise_parameter_count, 'bic_parameter_count': bic_parameter_count, 'parameter_count': bic_parameter_count})

def fit_json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Cannot serialize {type(value).__name__}.')

collect_samples = fit_collect_pre_and_cue_samples
fit_bistable = fit_fit_original_geometry
fit_linear = fit_linear_metrics
predict_bistable = fit_predict_alternative
predict_linear = core_predict_next_linear_qtick
rotation_matrix = core_rotation_matrix
fixed_points = core_bistable_zero_input_points
json_default = fit_json_default
