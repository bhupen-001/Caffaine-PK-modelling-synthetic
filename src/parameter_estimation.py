"""Parameter estimation and model evaluation for oral PK models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .pk_models import one_compartment_oral, two_compartment_oral


def fit_one_compartment(time_h, observed_mg_L, dose_mg):
    t = np.asarray(time_h, dtype=float)
    y = np.asarray(observed_mg_L, dtype=float)
    if len(t) != len(y) or len(t) < 4:
        raise ValueError("At least four paired observations are required.")

    def residual(log_params):
        ka, cl_f, v_f = np.exp(log_params)
        pred = one_compartment_oral(t, dose_mg, ka, cl_f, v_f)
        return pred - y

    result = least_squares(
        residual,
        x0=np.log([1.4, 5.0, 38.0]),
        bounds=(np.log([0.03, 0.1, 1.0]), np.log([10.0, 100.0, 500.0])),
        max_nfev=10000,
    )
    ka, cl_f, v_f = np.exp(result.x)
    pred = one_compartment_oral(t, dose_mg, ka, cl_f, v_f)
    return {
        "Ka_per_h": float(ka),
        "CL_over_F_L_h": float(cl_f),
        "V_over_F_L": float(v_f),
        "Ke_per_h": float(cl_f / v_f),
        "half_life_h": float(np.log(2.0) / (cl_f / v_f)),
        "RMSE_mg_L": float(np.sqrt(np.mean((pred - y) ** 2))),
        "success": bool(result.success),
        "predicted": pred,
        "residuals": y - pred,
    }


def fit_two_compartment(time_h, observed_mg_L, dose_mg):
    t = np.asarray(time_h, dtype=float)
    y = np.asarray(observed_mg_L, dtype=float)
    if len(t) != len(y) or len(t) < 7:
        raise ValueError("At least seven paired observations are required.")

    def residual(log_params):
        ka, cl_f, q_f, vc_f, vp_f = np.exp(log_params)
        pred = two_compartment_oral(t, dose_mg, ka, cl_f, q_f, vc_f, vp_f)
        return pred - y

    lower = np.log([0.03, 0.1, 0.01, 1.0, 1.0])
    upper = np.log([10.0, 100.0, 100.0, 500.0, 1000.0])
    starts = [
        [1.4, 5.0, 1.0, 35.0, 80.0],
        [1.0, 5.0, 4.0, 25.0, 100.0],
        [2.0, 6.0, 0.5, 45.0, 60.0],
    ]
    candidates = []
    for start in starts:
        result = least_squares(
            residual,
            x0=np.log(start),
            bounds=(lower, upper),
            max_nfev=12000,
            xtol=1e-9,
            ftol=1e-9,
            gtol=1e-9,
        )
        candidates.append(result)
    result = min(candidates, key=lambda r: np.sum(r.fun**2))
    ka, cl_f, q_f, vc_f, vp_f = np.exp(result.x)
    pred = two_compartment_oral(t, dose_mg, ka, cl_f, q_f, vc_f, vp_f)
    return {
        "Ka_per_h": float(ka),
        "CL_over_F_L_h": float(cl_f),
        "Q_over_F_L_h": float(q_f),
        "Vc_over_F_L": float(vc_f),
        "Vp_over_F_L": float(vp_f),
        "RMSE_mg_L": float(np.sqrt(np.mean((pred - y) ** 2))),
        "success": bool(result.success),
        "predicted": pred,
        "residuals": y - pred,
    }


def information_criteria(observed, predicted, n_parameters):
    y = np.asarray(observed, dtype=float)
    p = np.asarray(predicted, dtype=float)
    rss = float(np.sum((y - p) ** 2))
    n = len(y)
    rss_safe = max(rss, np.finfo(float).tiny)
    base = n * np.log(rss_safe / n)
    return {
        "RSS": rss,
        "RMSE_mg_L": float(np.sqrt(rss / n)),
        "MAE_mg_L": float(np.mean(np.abs(y - p))),
        "AIC": float(base + 2 * n_parameters),
        "BIC": float(base + n_parameters * np.log(n)),
    }
