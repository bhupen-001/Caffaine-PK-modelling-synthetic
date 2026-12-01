#!/usr/bin/env python3
"""Run NCA, compartmental fits, diagnostics, and figure generation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nca import calculate_nca
from src.pk_models import one_compartment_oral, two_compartment_oral
from src.parameter_estimation import (
    fit_one_compartment,
    fit_two_compartment,
    information_criteria,
)


def main():
    raw_path = ROOT / "data/raw/synthetic_caffeine_pk.csv"
    df = pd.read_csv(raw_path)
    if df.empty:
        raise RuntimeError("Synthetic dataset is empty. Run generate_synthetic_data.py first.")

    figure_dir = ROOT / "results/figures"
    table_dir = ROOT / "results/tables"
    parameter_dir = ROOT / "results/parameters"
    for folder in [figure_dir, table_dir, parameter_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    # Summarize the simulated cohort at each sampling time.
    summary = (
        df.groupby("time_h")["concentration_mg_L"]
        .agg(mean="mean", sd="std", n="count")
        .reset_index()
    )
    summary["sem"] = summary["sd"] / np.sqrt(summary["n"])
    summary.to_csv(ROOT / "data/processed/synthetic_caffeine_mean_profile.csv", index=False)

    quality = pd.DataFrame([{
        "n_subjects": int(df["subject_id"].nunique()),
        "n_observations": int(len(df)),
        "n_unique_sampling_times": int(df["time_h"].nunique()),
        "missing_values": int(df.isna().sum().sum()),
        "negative_concentrations": int((df["concentration_mg_L"] < 0).sum()),
        "minimum_concentration_mg_L": float(df["concentration_mg_L"].min()),
        "maximum_concentration_mg_L": float(df["concentration_mg_L"].max()),
        "predose_nonzero_observations": int(((df["time_h"] == 0) & (df["concentration_mg_L"] != 0)).sum()),
    }])
    quality.to_csv(table_dir / "data_quality_checks.csv", index=False)

    # Figure 1: all synthetic subject profiles and the cohort mean +/- SEM.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for sid, group in df.groupby("subject_id"):
        ax.plot(group["time_h"], group["concentration_mg_L"], marker="o", linewidth=0.8, alpha=0.28)
    ax.errorbar(summary["time_h"], summary["mean"], yerr=summary["sem"],
                fmt="o-", linewidth=2.2, capsize=3, label="Mean ± SEM")
    ax.set_xlabel("Time after oral dose (h)")
    ax.set_ylabel("Plasma concentration (mg/L)")
    ax.set_title("Synthetic caffeine concentration-time profiles (30 hypothetical subjects)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "01_synthetic_subject_profiles.png", dpi=300)
    plt.close(fig)

    # NCA on group mean profile. This is descriptive and not a subject-level NCA.
    dose = float(df["dose_mg"].iloc[0])
    nca = calculate_nca(summary["time_h"].to_numpy(), summary["mean"].to_numpy(), dose, terminal_start_h=8.0)
    nca_df = pd.DataFrame([{"analysis_population": "synthetic cohort mean profile", **nca}])
    nca_df.to_csv(table_dir / "nca_summary.csv", index=False)

    # Fit the mean profile. Keep the zero-time point; model predicts zero there.
    t = summary["time_h"].to_numpy(dtype=float)
    y = summary["mean"].to_numpy(dtype=float)
    one = fit_one_compartment(t, y, dose)
    two = fit_two_compartment(t, y, dose)

    one_ic = information_criteria(y, one["predicted"], n_parameters=3)
    two_ic = information_criteria(y, two["predicted"], n_parameters=5)
    comparison = pd.DataFrame([
        {"model": "One-compartment oral", "parameters": 3, **one_ic},
        {"model": "Two-compartment oral", "parameters": 5, **two_ic},
    ])
    comparison.to_csv(table_dir / "model_comparison.csv", index=False)
    pd.DataFrame({
        "time_h": t,
        "observed_mean_mg_L": y,
        "sem_mg_L": summary["sem"].to_numpy(),
        "one_compartment_predicted_mg_L": one["predicted"],
        "one_compartment_residual_mg_L": one["residuals"],
        "two_compartment_predicted_mg_L": two["predicted"],
        "two_compartment_residual_mg_L": two["residuals"],
    }).to_csv(table_dir / "mean_profile_model_predictions.csv", index=False)

    # Parameter estimates from the cohort mean profile.
    one_params = {k: v for k, v in one.items() if k not in {"predicted", "residuals", "success"}}
    two_params = {k: v for k, v in two.items() if k not in {"predicted", "residuals", "success"}}
    with (parameter_dir / "mean_profile_parameter_estimates.json").open("w") as f:
        json.dump({"one_compartment": one_params, "two_compartment": two_params,
                   "one_compartment_success": one["success"],
                   "two_compartment_success": two["success"]}, f, indent=2)

    # Figure 2: cohort mean +/- SEM and fitted curves.
    t_grid = np.linspace(0, float(t.max()), 300)
    one_curve = one_compartment_oral(t_grid, dose, one["Ka_per_h"], one["CL_over_F_L_h"], one["V_over_F_L"])
    two_curve = two_compartment_oral(t_grid, dose, two["Ka_per_h"], two["CL_over_F_L_h"],
                                     two["Q_over_F_L_h"], two["Vc_over_F_L"], two["Vp_over_F_L"])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(t, y, yerr=summary["sem"], fmt="o", capsize=3, label="Synthetic cohort mean ± SEM")
    ax.plot(t_grid, one_curve, linewidth=2, label="One-compartment fit")
    ax.plot(t_grid, two_curve, linewidth=2, linestyle="--", label="Two-compartment fit")
    ax.set_xlabel("Time after oral dose (h)")
    ax.set_ylabel("Plasma concentration (mg/L)")
    ax.set_title("Compartmental model fits to the synthetic cohort mean")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "02_model_fits.png", dpi=300)
    plt.close(fig)

    # Figure 3: one-compartment residuals.
    residuals = y - one["predicted"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axhline(0, linewidth=1)
    ax.scatter(t, residuals)
    ax.set_xlabel("Time after oral dose (h)")
    ax.set_ylabel("Observed mean − predicted (mg/L)")
    ax.set_title("One-compartment model residuals")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "03_one_compartment_residuals.png", dpi=300)
    plt.close(fig)

    # Fit one-compartment model separately to each synthetic subject.
    individual_rows = []
    for sid, group in df.groupby("subject_id"):
        group = group.sort_values("time_h")
        fit = fit_one_compartment(group["time_h"].to_numpy(),
                                  group["concentration_mg_L"].to_numpy(), dose)
        individual_rows.append({
            "subject_id": sid,
            "Ka_per_h": fit["Ka_per_h"],
            "CL_over_F_L_h": fit["CL_over_F_L_h"],
            "V_over_F_L": fit["V_over_F_L"],
            "Ke_per_h": fit["Ke_per_h"],
            "half_life_h": fit["half_life_h"],
            "RMSE_mg_L": fit["RMSE_mg_L"],
            "success": fit["success"],
        })
    individual = pd.DataFrame(individual_rows)
    individual.to_csv(table_dir / "individual_one_compartment_estimates.csv", index=False)

    # Figure 4: fitted individual parameter distributions.
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, col, label in zip(
        axes,
        ["Ka_per_h", "CL_over_F_L_h", "V_over_F_L"],
        ["Ka (1/h)", "CL/F (L/h)", "V/F (L)"],
    ):
        ax.hist(individual[col].dropna(), bins=10)
        ax.set_xlabel(label)
        ax.set_ylabel("Number of subjects")
        ax.grid(True, alpha=0.2)
    fig.suptitle("Individual one-compartment parameter estimates (synthetic subjects)")
    fig.tight_layout()
    fig.savefig(figure_dir / "04_individual_parameter_distributions.png", dpi=300)
    plt.close(fig)

    # Parameter recovery: compare mean-profile fitted values with typical simulation inputs.
    with (ROOT / "data/metadata/simulation_design.json").open() as f:
        design = json.load(f)
    truth = design["typical_simulation_parameters"]
    recovery_rows = []
    for parameter, truth_key in [
        ("Ka_per_h", "Ka_per_h"),
        ("CL_over_F_L_h", "CL_over_F_L_h"),
        ("V_over_F_L", "V_over_F_L"),
    ]:
        estimate = one[parameter]
        target = truth[truth_key]
        recovery_rows.append({
            "parameter": parameter,
            "simulation_typical_value": target,
            "estimated_from_mean_profile": estimate,
            "relative_error_percent": 100.0 * (estimate - target) / target,
        })
    pd.DataFrame(recovery_rows).to_csv(table_dir / "parameter_recovery.csv", index=False)

    # Summary text for reproducibility and quick interpretation.
    lines = [
        "SYNTHETIC DATA ANALYSIS - NOT CLINICAL EVIDENCE",
        f"Subjects: {df['subject_id'].nunique()}",
        f"Observations: {len(df)}",
        f"Dose: {dose:g} mg orally (simulated)",
        f"One-compartment mean-profile estimates: Ka={one['Ka_per_h']:.4g} 1/h, "
        f"CL/F={one['CL_over_F_L_h']:.4g} L/h, V/F={one['V_over_F_L']:.4g} L",
        f"Two-compartment mean-profile RMSE: {two['RMSE_mg_L']:.5g} mg/L",
        f"One-compartment mean-profile RMSE: {one['RMSE_mg_L']:.5g} mg/L",
        f"NCA half-life from mean profile: {nca['half_life_h']:.4g} h",
        "Interpretation: the data were generated from a one-compartment oral model; model comparison is a computational recovery exercise.",
    ]
    (ROOT / "results/analysis_summary.txt").write_text("\n".join(lines) + "\n")

    print("Analysis completed.")
    print("One-compartment mean-profile estimates:", one_params)
    print("Two-compartment mean-profile estimates:", two_params)
    print("Model comparison:\n", comparison.to_string(index=False))
    print("NCA summary:\n", nca_df.to_string(index=False))


if __name__ == "__main__":
    main()
