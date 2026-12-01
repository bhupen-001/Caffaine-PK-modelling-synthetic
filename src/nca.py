"""Basic non-compartmental analysis (NCA) utilities."""
from __future__ import annotations

import numpy as np
from scipy.stats import linregress
from scipy.integrate import trapezoid


def calculate_nca(
    time_h: np.ndarray,
    concentration_mg_L: np.ndarray,
    dose_mg: float,
    terminal_start_h: float = 8.0,
) -> dict[str, float]:
    """Calculate observed NCA metrics using linear-up/log-down-free trapezoids.

    This teaching implementation uses the linear trapezoidal rule over the
    complete profile and log-linear regression over the selected terminal
    points. The terminal_start_h choice must be justified from diagnostics.
    """
    t = np.asarray(time_h, dtype=float)
    c = np.asarray(concentration_mg_L, dtype=float)
    if t.ndim != 1 or c.ndim != 1 or len(t) != len(c) or len(t) < 3:
        raise ValueError("time and concentration must be equal-length 1D arrays (>=3 points).")
    if dose_mg <= 0 or np.any(t < 0) or np.any(c < 0):
        raise ValueError("Dose must be positive; time and concentrations must be non-negative.")

    order = np.argsort(t)
    t, c = t[order], c[order]
    if np.any(np.diff(t) <= 0):
        raise ValueError("Sampling times must be unique and strictly increasing.")

    cmax_idx = int(np.argmax(c))
    auc_last = float(trapezoid(c, t))
    terminal_mask = (t >= terminal_start_h) & (c > 0)
    if terminal_mask.sum() < 3:
        raise ValueError("At least three positive terminal observations are required.")

    fit = linregress(t[terminal_mask], np.log(c[terminal_mask]))
    lambda_z = float(-fit.slope)
    if lambda_z <= 0:
        raise ValueError("Terminal slope is not negative; cannot estimate half-life.")

    clast = float(c[-1])
    auc_extra = clast / lambda_z
    auc_inf = auc_last + auc_extra
    return {
        "Cmax_mg_L": float(c[cmax_idx]),
        "Tmax_h": float(t[cmax_idx]),
        "AUC_0_last_mg_h_L": auc_last,
        "lambda_z_per_h": lambda_z,
        "half_life_h": float(np.log(2.0) / lambda_z),
        "AUC_extra_mg_h_L": auc_extra,
        "AUC_0_inf_mg_h_L": auc_inf,
        "AUC_extrapolated_percent": float(100.0 * auc_extra / auc_inf),
        "CL_over_F_from_AUC_L_h": float(dose_mg / auc_inf),
        "terminal_r_squared": float(fit.rvalue**2),
    }
