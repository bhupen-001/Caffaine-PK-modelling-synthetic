"""Mechanistic PK model functions for the synthetic caffeine project."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def one_compartment_oral(
    time_h: np.ndarray,
    dose_mg: float,
    ka_h: float,
    cl_over_f_L_h: float,
    v_over_f_L: float,
) -> np.ndarray:
    """One-compartment model with first-order oral absorption/elimination.

    CL/F and V/F are apparent parameters. Their ratio gives ke (1/h).
    Concentrations are returned in mg/L.
    """
    t = np.asarray(time_h, dtype=float)
    if dose_mg <= 0 or ka_h <= 0 or cl_over_f_L_h <= 0 or v_over_f_L <= 0:
        raise ValueError("Dose and PK parameters must be positive.")
    if np.any(t < 0):
        raise ValueError("Time values must be non-negative.")

    ke = cl_over_f_L_h / v_over_f_L
    delta = ka_h - ke
    if abs(delta) < 1e-8:
        concentration = (dose_mg / v_over_f_L) * ka_h * t * np.exp(-ka_h * t)
    else:
        concentration = (
            (dose_mg / v_over_f_L)
            * (ka_h / delta)
            * (np.exp(-ke * t) - np.exp(-ka_h * t))
        )
    return np.maximum(concentration, 0.0)


def two_compartment_oral(
    time_h: np.ndarray,
    dose_mg: float,
    ka_h: float,
    cl_over_f_L_h: float,
    q_over_f_L_h: float,
    vc_over_f_L: float,
    vp_over_f_L: float,
) -> np.ndarray:
    """Two-compartment oral model with first-order absorption and elimination.

    Apparent parameters are used throughout: CL/F, Q/F, Vc/F and Vp/F.
    The central-compartment concentration is returned in mg/L.
    """
    t = np.asarray(time_h, dtype=float)
    params = [dose_mg, ka_h, cl_over_f_L_h, q_over_f_L_h, vc_over_f_L, vp_over_f_L]
    if any(p <= 0 for p in params):
        raise ValueError("Dose and PK parameters must be positive.")
    if t.ndim != 1 or len(t) == 0 or np.any(t < 0):
        raise ValueError("time_h must be a non-empty one-dimensional array >= 0.")
    if np.any(np.diff(t) < 0):
        raise ValueError("time_h must be sorted in ascending order.")

    k10 = cl_over_f_L_h / vc_over_f_L
    k12 = q_over_f_L_h / vc_over_f_L
    k21 = q_over_f_L_h / vp_over_f_L

    def rhs(_time: float, state: np.ndarray) -> list[float]:
        ag, ac, ap = state
        return [
            -ka_h * ag,
            ka_h * ag - (k10 + k12) * ac + k21 * ap,
            k12 * ac - k21 * ap,
        ]

    # solve_ivp requires a non-zero integration interval.
    positive_times = t[t > 0]
    if len(positive_times) == 0:
        return np.zeros_like(t)
    t_eval = np.unique(positive_times)
    sol = solve_ivp(
        rhs,
        (0.0, float(t_eval[-1])),
        (dose_mg, 0.0, 0.0),
        t_eval=t_eval,
        method="LSODA",
        rtol=1e-7,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"Two-compartment integration failed: {sol.message}")

    concentration_by_time = sol.y[1] / vc_over_f_L
    lookup = dict(zip(t_eval, concentration_by_time))
    return np.array([0.0 if x == 0 else lookup[x] for x in t], dtype=float)
