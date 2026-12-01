#!/usr/bin/env python3
"""Generate a reproducible synthetic caffeine PK dataset (not clinical data)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
META_DIR = ROOT / "data" / "metadata"
RESULTS_DIR = ROOT / "results" / "parameters"


def lognormal_draw(rng, typical, cv):
    sigma = np.sqrt(np.log1p(cv**2))
    return float(typical * np.exp(rng.normal(0.0, sigma)))


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    seed = 20261201
    rng = np.random.default_rng(seed)

    # Typical simulation parameters. These are design inputs, not measured values.
    dose_mg = 100.0
    typical = {"Ka_per_h": 1.60, "CL_over_F_L_h": 5.50, "V_over_F_L": 40.0}
    cv = {"Ka": 0.15, "CL_over_F": 0.20, "V_over_F": 0.15}
    proportional_error = 0.06
    additive_error_mg_L = 0.005
    n_subjects = 30
    times_h = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0,
                        6.0, 8.0, 12.0, 16.0, 24.0])

    rows = []
    subject_truth = []
    for i in range(1, n_subjects + 1):
        sid = f"S{i:02d}"
        ka_i = lognormal_draw(rng, typical["Ka_per_h"], cv["Ka"])
        cl_i = lognormal_draw(rng, typical["CL_over_F_L_h"], cv["CL_over_F"])
        v_i = lognormal_draw(rng, typical["V_over_F_L"], cv["V_over_F"])
        weight = float(np.clip(rng.normal(70.0, 9.0), 50.0, 95.0))
        age = int(rng.integers(18, 46))
        ke_i = cl_i / v_i

        for t in times_h:
            if t == 0:
                true_c = 0.0
            else:
                delta = ka_i - ke_i
                if abs(delta) < 1e-8:
                    true_c = dose_mg / v_i * ka_i * t * np.exp(-ka_i * t)
                else:
                    true_c = (dose_mg / v_i) * (ka_i / delta) * (
                        np.exp(-ke_i * t) - np.exp(-ka_i * t)
                    )
            if t == 0:
                # Predose baseline is fixed at zero for this simulated single-dose experiment.
                observed = 0.0
            else:
                sd = np.sqrt((proportional_error * true_c) ** 2 + additive_error_mg_L**2)
                observed = max(0.0, float(true_c + rng.normal(0.0, sd)))
            rows.append({
                "subject_id": sid,
                "time_h": float(t),
                "dose_mg": dose_mg,
                "body_weight_kg": round(weight, 1),
                "age_years": age,
                "concentration_mg_L": observed,
            })

        subject_truth.append({
            "subject_id": sid,
            "Ka_per_h_simulation_truth": ka_i,
            "CL_over_F_L_h_simulation_truth": cl_i,
            "V_over_F_L_simulation_truth": v_i,
            "Ke_per_h_simulation_truth": ke_i,
        })

    df = pd.DataFrame(rows)
    raw_path = RAW_DIR / "synthetic_caffeine_pk.csv"
    df.to_csv(raw_path, index=False, float_format="%.8g")

    # Simulation truth is kept separate from the observed dataset.
    truth_df = pd.DataFrame(subject_truth)
    truth_df.to_csv(RESULTS_DIR / "simulation_truth_by_subject.csv", index=False)

    metadata = {
        "dataset_status": "SYNTHETIC - NOT CLINICAL OR EXPERIMENTAL DATA",
        "description": "Synthetic oral caffeine concentration-time data for 30 hypothetical subjects.",
        "random_seed": seed,
        "n_subjects": n_subjects,
        "dose_mg": dose_mg,
        "sampling_times_h": times_h.tolist(),
        "structural_model_used_to_generate_data": "One-compartment oral model with first-order absorption and elimination",
        "typical_simulation_parameters": typical,
        "interindividual_coefficient_of_variation": cv,
        "residual_error_model": {
            "description": "Additive plus proportional normal error",
            "proportional_error_fraction": proportional_error,
            "additive_error_sd_mg_L": additive_error_mg_L,
        },
        "important_limitations": [
            "No real participants or clinical observations are represented.",
            "The simulated population is hypothetical.",
            "The data are generated from a one-compartment model and are not evidence that caffeine follows this model in patients.",
            "Body weight and age are included as descriptive synthetic covariates and are not used to generate clearance or volume.",
        ],
    }
    (META_DIR / "simulation_design.json").write_text(json.dumps(metadata, indent=2) + "\n")

    summary = (
        df.groupby("time_h")["concentration_mg_L"]
        .agg(mean_concentration_mg_L="mean", sd_mg_L="std", n="count")
        .reset_index()
    )
    summary["sem_mg_L"] = summary["sd_mg_L"] / np.sqrt(summary["n"])
    summary.to_csv(ROOT / "data" / "processed" / "synthetic_caffeine_mean_profile.csv", index=False)

    print(f"Wrote {len(df)} synthetic observations for {n_subjects} subjects to {raw_path}")
    print("Dataset is synthetic; do not describe it as clinical or experimental data.")


if __name__ == "__main__":
    main()
